"""Beat-Locked 1:1 Video Editor driven by Video Forms (16:9, 9:16, 4:5, etc.).

Guarantees that every narration Beat is matched 1:1 in duration and visual content
to shots carved strictly from that Beat's `source_range`, with:
- Scene-boundary awareness (PySceneDetect via core.scene_mapper)
- Exclusion of unusable visual ranges (ads/sponsors/credits)
- Micro-cuts + subtle zoom/speed/mirror transforms for YouTube Content ID safety
- Original Dialogue Inserts (preserving original clip audio for punchy moments)
- CapCut color adjustments, optional blur masks, ASS/SRT subtitles, BGM + -14 LUFS master
- Automatic GPU acceleration (NVENC -> QSV -> AMF -> libx264) via core.hardware_manager
"""

from __future__ import annotations

import json
import logging
import os
import random
import subprocess
from pathlib import Path
from typing import Any

import core  # ensures sys.path
from core import capcut_filters, hardware_manager
from core.ai_transition_sound_director import AITransitionSoundDirector
from core import cancel_manager
from core.config_manager import atomic_write_json
from core.font_manager import hex_to_ass_color
from core.voice_engine import probe_audio_duration, write_beats_srt

logger = logging.getLogger("BeatLockedEditor")
CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def _swap_cmd_to_cpu_x264(cmd: list[str]) -> list[str] | None:
    """Replace hardware H.264 encoder args (nvenc/qsv/amf) with libx264 for automatic fallback."""
    hw_encs = {"h264_nvenc", "h264_qsv", "h264_amf"}
    enc_idx = -1
    for i, tok in enumerate(cmd):
        if tok in hw_encs:
            enc_idx = i
            break
    if enc_idx < 0:
        return None
    out: list[str] = []
    skip_next = False
    for i, tok in enumerate(cmd):
        if skip_next:
            skip_next = False
            continue
        if i == enc_idx:
            out.extend(["libx264", "-preset", "veryfast", "-crf", "20", "-threads", "4"])
            continue
        if tok in ("-preset", "-cq", "-global_quality", "-quality") and i > enc_idx and i < enc_idx + 8:
            skip_next = True
            continue
        out.append(tok)
    return out


def _exec_proc_cancellable(cmd: list[str]) -> tuple[int, str, str]:
    cancel_manager.check_cancelled()
    # BELOW_NORMAL_PRIORITY_CLASS (0x4000) keeps Windows UI & mouse 100% responsive during GPU/CPU FFmpeg renders
    low_prio_flags = (CREATE_NO_WINDOW | 0x00004000) if os.name == "nt" else 0
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=low_prio_flags,
    )
    cancel_manager.register_proc(proc)
    try:
        out, err = proc.communicate()
    finally:
        cancel_manager.unregister_proc(proc)
    cancel_manager.check_cancelled()
    return proc.returncode, out or "", err or ""


def _run_ffmpeg(cmd: list[str], label: str = "ffmpeg") -> None:
    rc, out, err = _exec_proc_cancellable(cmd)
    if rc == 0:
        return
    # Consistent GPU -> CPU fallback across ALL render steps (shots, original inserts, final master)
    cpu_cmd = _swap_cmd_to_cpu_x264(cmd)
    if cpu_cmd is not None:
        logger.warning("⚠️ [%s] GPU encoder lỗi (code %d) → Tự chuyển sang CPU libx264...", label, rc)
        rc2, out2, err2 = _exec_proc_cancellable(cpu_cmd)
        if rc2 == 0:
            return
        tail = (err2 or out2 or "")[-1200:]
        raise RuntimeError(f"Lỗi {label} cả GPU lẫn CPU (code {rc2}):\n{tail}")
    tail = (err or out or "")[-1200:]
    raise RuntimeError(f"Lỗi {label} (code {rc}):\n{tail}")


def _ffmpeg_escape_path(p: str | Path) -> str:
    """Escape Windows path for FFmpeg filter options like subtitles='...'."""
    s = str(Path(p).resolve()).replace("\\", "/")
    s = s.replace(":", "\\:")
    s = s.replace("'", "\\'")
    return s


def _find_peak_motion_window(
    video_path: str,
    safe_s: float,
    safe_e: float,
    need_dur: float,
) -> tuple[float, float] | None:
    """Scan a single Hook shot with OpenCV (~0.1s) to center the cut on its peak-motion moment."""
    if not video_path or not os.path.isfile(video_path):
        return None
    avail = safe_e - safe_s
    if avail <= need_dur + 0.6:
        return None
    try:
        import cv2
        import numpy as np

        cap = cv2.VideoCapture(video_path)
        step = 0.5
        ts: list[float] = []
        grays: list[np.ndarray] = []
        t = safe_s
        while t <= safe_e:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frm = cap.read()
            if ok and frm is not None and frm.size > 0:
                ts.append(t)
                grays.append(cv2.resize(cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY), (120, 68)))
            t += step
        cap.release()
        if len(grays) < 3:
            return None

        diffs = [float(np.mean(cv2.absdiff(grays[i], grays[i + 1]))) for i in range(len(grays) - 1)]
        win_steps = max(1, int(round(need_dur / step)))
        if win_steps >= len(diffs):
            return None
        best_i = max(range(len(diffs) - win_steps + 1), key=lambda i: sum(diffs[i : i + win_steps]))
        src_s = round(max(safe_s, min(safe_e - need_dur, ts[best_i])), 3)
        src_e = round(min(safe_e, src_s + need_dur), 3)
        return (src_s, src_e) if (src_e - src_s >= need_dur * 0.85) else None
    except Exception:
        return None


def _overlaps_any(start: float, end: float, blocked: list[tuple[float, float]]) -> bool:
    for bs, be in blocked:
        if start < be and end > bs:
            return True
    return False


def _subtract_blocked(
    start: float, end: float, blocked: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Return sub-intervals of [start, end] that do not overlap any blocked range."""
    segs = [(start, end)]
    for bs, be in blocked:
        nxt = []
        for s, e in segs:
            if e <= bs or s >= be:
                nxt.append((s, e))
            else:
                if s < bs:
                    nxt.append((s, bs))
                if e > be:
                    nxt.append((be, e))
        segs = nxt
    return [(round(s, 3), round(e, 3)) for s, e in segs if e - s >= 0.6]


def _detect_scene_boundaries(proxy_or_src: str, duration_sec: float) -> tuple[list[tuple[float, float]], list[float]]:
    """Use core.scene_mapper.build_scene_map to return (macro_scenes, raw_cut_timestamps)."""
    try:
        from core.scene_mapper import build_scene_map

        scenes = build_scene_map(proxy_or_src)
        out: list[tuple[float, float]] = []
        raw_cuts: set[float] = set()
        for sc in scenes or []:
            if isinstance(sc, dict):
                s = float(sc.get("start", 0.0))
                e = float(sc.get("end", 0.0))
                raw_cuts.add(round(s, 3))
                raw_cuts.add(round(e, 3))
                for sub in sc.get("sub_scenes") or []:
                    if isinstance(sub, dict):
                        if sub.get("start") is not None:
                            raw_cuts.add(round(float(sub["start"]), 3))
                        if sub.get("end") is not None:
                            raw_cuts.add(round(float(sub["end"]), 3))
            elif isinstance(sc, (list, tuple)) and len(sc) >= 2:
                s, e = float(sc[0]), float(sc[1])
                raw_cuts.add(round(s, 3))
                raw_cuts.add(round(e, 3))
            else:
                continue
            if e - s >= 0.8:
                out.append((max(0.0, s), min(duration_sec, e)))
        if len(out) >= 3:
            return out, sorted(raw_cuts)
    except Exception as exc:
        logger.warning("PySceneDetect không khả dụng hoặc lỗi (%s), dùng phân đoạn tự động.", exc)

    step = 4.0
    out = []
    cur = 0.0
    while cur < duration_sec:
        nxt = min(duration_sec, cur + step)
        if nxt - cur >= 0.8:
            out.append((cur, nxt))
        cur = nxt
    return out, []


def _snap_shot_away_from_flash_cuts(
    src_s: float,
    src_e: float,
    raw_cuts: list[float],
    source_duration: float,
    min_edge_margin: float = 0.9,
) -> tuple[float, float]:
    """Snap shot in/out points away from nearby raw scene cuts (<0.9s) to prevent rapid double-flash cuts."""
    if not raw_cuts or src_e - src_s < 1.2:
        return src_s, src_e

    orig_len = src_e - src_s
    new_s, new_e = src_s, src_e

    # 1. If a raw cut occurs within 0.9s AFTER src_s, shift src_s cleanly past that cut
    near_start = [t for t in raw_cuts if new_s + 0.05 < t < new_s + min_edge_margin]
    if near_start:
        cand_s = near_start[-1] + 0.04
        cand_e = min(source_duration, cand_s + orig_len)
        if cand_e - cand_s >= orig_len * 0.85:
            new_s, new_e = cand_s, cand_e

    # 2. If a raw cut occurs within 0.9s BEFORE src_e, end cleanly right before that cut
    near_end = [t for t in raw_cuts if new_e - min_edge_margin < t < new_e - 0.05]
    if near_end:
        cand_e = near_end[0] - 0.04
        if cand_e - new_s >= max(1.6, orig_len * 0.72):
            new_e = cand_e

    return round(new_s, 3), round(new_e, 3)


def _find_voice_pause_splits(audio_path: str, total_dur: float, n_splits: int) -> list[float]:
    """Detect natural pauses between sentences in a Beat WAV via ffmpeg silencedetect.

    Returns `n_splits` durations summing to `total_dur` so visual shot cuts land
    right on natural speech pauses rather than mid-word.
    """
    if n_splits <= 1 or not audio_path or not os.path.isfile(audio_path):
        return [round(total_dur, 3)]

    import re
    pauses: list[float] = []
    try:
        res = subprocess.run(
            ["ffmpeg", "-i", audio_path, "-af", "silencedetect=noise=-35dB:d=0.12", "-f", "null", "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=CREATE_NO_WINDOW,
            timeout=60,
        )
        starts = [float(x) for x in re.findall(r"silence_start:\s*([0-9.]+)", res.stderr or "")]
        ends = [float(x) for x in re.findall(r"silence_end:\s*([0-9.]+)", res.stderr or "")]
        for s, e in zip(starts, ends):
            mid = (s + e) / 2.0
            if 1.8 <= mid <= total_dur - 1.8:
                pauses.append(round(mid, 3))
    except Exception:
        pass

    # Choose `n_splits - 1` cut points closest to ideal even spacing, snapped to real pauses
    cut_points: list[float] = []
    for k in range(1, n_splits):
        ideal = total_dur * (k / n_splits)
        lo = (cut_points[-1] if cut_points else 0.0) + 1.8
        hi = total_dur - 1.8 * (n_splits - k)
        cands = [p for p in pauses if lo <= p <= hi]
        if cands:
            best = min(cands, key=lambda p: abs(p - ideal))
            cut_points.append(best)
        else:
            cut_points.append(round(max(lo, min(hi, ideal)), 3))

    durs: list[float] = []
    prev = 0.0
    for cp in cut_points:
        durs.append(round(cp - prev, 3))
        prev = cp
    durs.append(round(max(0.2, total_dur - prev), 3))
    return durs


class BeatLockedEditor:
    """Plans shot-level timelines locked 1:1 to Atomic Shots & Beat voice pauses, renders with GPU."""

    def __init__(self, form: dict[str, Any], variant_index: int = 1, random_mirror: bool = False):
        self.form = form
        canvas = form.get("canvas") or {}
        self.width = int(canvas.get("width", 1920))
        self.height = int(canvas.get("height", 1080))
        self.fps = int(canvas.get("fps", 30))
        self.hw = hardware_manager.get_hardware_profile()
        self.variant_index = max(1, int(variant_index or 1))
        self.random_mirror = bool(random_mirror)
        self.rng = random.Random(42 + self.variant_index * 9973)
        self._mirror_by_src: dict[str, bool] = {}

    _text_detect_cache: dict[tuple[str, int, int], bool] = {}

    @classmethod
    def segment_has_visible_text(cls, video_path: str, start_sec: float, end_sec: float) -> bool:
        """Fast OpenCV check (~6ms) detecting burned-in captions, titles, banners, or signage on [start_sec, end_sec].

        Prevents `random_mirror` from flipping readable text backwards (e.g. 'MIKE', 'CHEVROLET', 'DAVE'S',
        'AFTER', 'TO DO LIST', or burned-in TikTok yellow/white subtitles).
        """
        if not video_path or not os.path.isfile(video_path):
            return False
        key = (os.path.abspath(video_path), int(round(start_sec * 2)), int(round(end_sec * 2)))
        if key in cls._text_detect_cache:
            return cls._text_detect_cache[key]

        has_text = False
        try:
            import cv2
            import numpy as np

            cap = cv2.VideoCapture(video_path)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            dur = max(0.2, float(end_sec) - float(start_sec))
            sample_times = (
                float(start_sec) + dur * 0.20,
                float(start_sec) + dur * 0.52,
                float(start_sec) + dur * 0.82,
            )
            k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
            k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 2))

            for t_sec in sample_times:
                f_idx = max(0, min(max(0, n_frames - 1), int(round(t_sec * fps)))) if n_frames > 0 else int(round(t_sec * fps))
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                ok, frm = cap.read()
                if not ok or frm is None:
                    continue
                gray = cv2.resize(cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY), (640, 360))
                gx = np.abs(cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)).astype(np.float32)
                gy = np.abs(cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3)).astype(np.float32)
                # Strong vertical character strokes over horizontal background
                v_stroke = np.clip(gx - 0.55 * gy, 0, 255).astype(np.uint8)
                _, bw = cv2.threshold(v_stroke, 105, 255, cv2.THRESH_BINARY)
                merged = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k_close)
                merged = cv2.morphologyEx(merged, cv2.MORPH_OPEN, k_open)

                num_lbl, _lbls, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
                word_boxes_in_frame = 0
                for lbl_i in range(1, num_lbl):
                    x, y, w, h, area = (
                        int(stats[lbl_i, cv2.CC_STAT_LEFT]),
                        int(stats[lbl_i, cv2.CC_STAT_TOP]),
                        int(stats[lbl_i, cv2.CC_STAT_WIDTH]),
                        int(stats[lbl_i, cv2.CC_STAT_HEIGHT]),
                        int(stats[lbl_i, cv2.CC_STAT_AREA]),
                    )
                    if w < 38 or h < 9 or h > 62:
                        continue
                    aspect = w / float(max(1, h))
                    fill = area / float(max(1, w * h))
                    if not (2.4 <= aspect <= 20.0 and 0.34 <= fill <= 0.94):
                        continue
                    patch_g = gray[y : y + h, x : x + w]
                    patch_v = bw[y : y + h, x : x + w]
                    # True text has high local luminance contrast (outline/stroke vs fill) + >= 5 distinct letter stroke columns
                    contrast = float(np.percentile(patch_g, 96) - np.percentile(patch_g, 8))
                    col_hits = (patch_v.mean(axis=0) > 42.0).astype(np.int32)
                    transitions = int(np.sum(np.abs(np.diff(col_hits)))) // 2
                    if contrast >= 115.0 and transitions >= 5:
                        word_boxes_in_frame += 1
                        if word_boxes_in_frame >= 1 and (w >= 54 or transitions >= 7):
                            has_text = True
                            break
                if has_text:
                    break
            cap.release()
        except Exception:
            has_text = False

        if len(cls._text_detect_cache) > 2048:
            cls._text_detect_cache.clear()
        cls._text_detect_cache[key] = has_text
        return has_text

    def _get_source_mirror(self, source_video: str, mirror_prob: float) -> bool:
        """Lock ONE consistent horizontal orientation per source video (never coin-flipping every 5s Beat!)."""
        key = str(source_video or "__default__")
        if key not in self._mirror_by_src:
            self._mirror_by_src[key] = (self.rng.random() < mirror_prob) if mirror_prob > 0.0 else False
        return self._mirror_by_src[key]

    def plan_timeline_from_catalog(
        self,
        beats: list[dict[str, Any]],
        shot_catalog: dict[str, Any],
        unusable_shot_ids: list[str] | None = None,
        avoid_shot_ids: list[str] | None = None,
        shot_groups: list[dict[str, Any]] | None = None,
        proxy_video: str = "",
        final_speed: float = 1.0,
    ) -> list[dict[str, Any]]:
        """Assemble clean voice-elastic visual segments strictly inside `ValidMediaDomain` (ZERO forbidden leaks, ZERO phantom windows)."""
        from review_engine.contracts import infer_source_id, make_source_hash
        from review_engine.timeline_solver import (
            SolvePolicy,
            _subtract_used,
            build_valid_media_domains,
            solve_beat_clips,
        )

        unusable_set = set(str(x) for x in (unusable_shot_ids or []) if x)
        avoid_set = set(str(x) for x in (avoid_shot_ids or []) if x)
        raw_catalog_shots = [s for s in (shot_catalog.get("shots") or []) if isinstance(s, dict)]
        domains = build_valid_media_domains(raw_catalog_shots, unusable_shot_ids=unusable_set)

        all_shots: list[dict[str, Any]] = []
        for _rs in raw_catalog_shots:
            _sid = str(_rs.get("shot_id") or "")
            if not _sid or (not _rs.get("usable")) or (_sid in unusable_set):
                continue
            _sv = str(_rs.get("source_video") or "")
            _dom = domains.get(_sv)
            _cs = float(_rs.get("clean_start", _rs.get("start") or 0.0))
            _ce = float(_rs.get("clean_end", _rs.get("end") or _cs))
            if _dom is not None and not _dom.clip_interval(_cs, _ce, min_len=0.35):
                continue
            all_shots.append(_rs)

        if not all_shots:
            all_shots = [
                s for s in raw_catalog_shots
                if s.get("usable") and str(s.get("shot_id") or "") not in unusable_set
            ]
        if not all_shots:
            raise RuntimeError("Không còn cảnh hợp lệ nào sau khi lọc bỏ vùng cấm / Outro.")

        shot_map = {str(s["shot_id"]): s for s in all_shots}

        shot_to_group: dict[str, int] = {}
        group_to_shots: dict[int, list[dict[str, Any]]] = {}
        for g in shot_groups or []:
            if not isinstance(g, dict) or g.get("is_junk_or_promo"):
                continue
            gid = int(g.get("group_id") or 0)
            g_list = [shot_map[str(sid)] for sid in (g.get("shot_ids") or []) if str(sid) in shot_map]
            if gid and g_list:
                group_to_shots[gid] = g_list
                g_vrole = str(g.get("visual_role") or "").strip().lower()
                g_pzone = str(g.get("peak_zone") or "").strip().lower()
                for s in g_list:
                    shot_to_group[str(s["shot_id"])] = gid
                    if g_vrole and not s.get("visual_role"):
                        s["visual_role"] = g_vrole
                    if g_pzone in ("early", "middle", "late") and not s.get("peak_zone"):
                        s["peak_zone"] = g_pzone

        ed_cfg = self.form.get("editing") or {}
        z_min = float(ed_cfg.get("zoom_min", 1.0))
        z_max = float(ed_cfg.get("zoom_max", 1.0))
        mirror_prob = 0.30 if self.random_mirror else float(ed_cfg.get("mirror_probability", 0.0))
        eff_post_speed = max(0.5, min(2.0, float(final_speed or 1.0)))
        min_seg_sec = round(max(0.90, 0.90 * eff_post_speed), 3)

        used_shot_ids: set[str] = set()
        used_intervals: list[tuple[str, float, float]] = []
        hook_intervals: list[tuple[str, str, float, float]] = []
        last_body_end_by_src: dict[tuple[str, str], float] = {}
        unbroken_run_by_src: dict[tuple[str, str], float] = {}
        VALID_BEAT_ROLES = {"hook", "setup", "escalation", "climax", "payoff"}
        planned_beats: list[dict[str, Any]] = []

        # Reserve valid middle original_insert intervals inside ValidMediaDomain
        for b in beats:
            ins = b.get("original_insert") or {}
            if isinstance(ins, dict) and ins.get("enabled"):
                i_s = float(ins.get("start") or 0.0)
                i_e = float(ins.get("end") or 0.0)
                i_src = str(ins.get("source_video") or "")
                dom_ins = domains.get(i_src)
                if dom_ins is not None:
                    clipped_ins = dom_ins.clip_interval(i_s, i_e, min_len=1.2)
                    if not clipped_ins:
                        ins["enabled"] = False
                        continue
                    i_s, i_e = clipped_ins[0]
                    ins["start"], ins["end"] = i_s, i_e
                if i_e - i_s >= 1.2:
                    used_intervals.append((i_src, i_s, i_e))

        is_multi_src = any(str(s.get("shot_id") or "").startswith("V2_") for s in all_shots)

        for beat_idx, beat in enumerate(beats, start=1):
            need_dur = float(beat.get("audio_duration_sec") or 0.0)
            if need_dur <= 0.05:
                continue

            pref_ids = [str(sid) for sid in (beat.get("shot_ids") or []) if str(sid) in shot_map]
            if self.variant_index > 1 and len(pref_ids) > 1:
                fresh_pref = [sid for sid in pref_ids if sid not in avoid_set]
                pref_ids = fresh_pref + [sid for sid in pref_ids if sid not in fresh_pref]

            beat_src_video = str(shot_map[pref_ids[0]].get("source_video") or "") if pref_ids else ""
            same_src_shots = (
                [s for s in all_shots if str(s.get("source_video") or "") == beat_src_video]
                if beat_src_video
                else all_shots
            ) or all_shots
            same_src_ids = {str(s["shot_id"]) for s in same_src_shots}

            if not pref_ids:
                unused_same = [s for s in same_src_shots if str(s["shot_id"]) not in used_shot_ids] or same_src_shots
                pos = min(len(unused_same) - 1, int(((beat_idx - 1) / max(1, len(beats))) * len(unused_same)))
                pref_ids = [str(unused_same[max(0, pos)]["shot_id"])]

            first_sh = shot_map[pref_ids[0]]
            target_src_path_p02 = str(first_sh.get("source_video") or "")
            target_src_id_p02 = infer_source_id(str(first_sh["shot_id"]), fallback="V1")
            target_src_hash_p02 = make_source_hash(target_src_path_p02)
            src_key_p02 = (target_src_id_p02, target_src_hash_p02)
            # Random ~30% per-beat mirror (consistent within the same Beat, breaks Content ID across Beats without 50/50 dizziness!)
            beat_mirror = (self.rng.random() < mirror_prob) if mirror_prob > 0.0 else False

            detected_mode_str = str(
                beat.get("narrative_mode")
                or shot_catalog.get("narrative_mode")
                or ("multi_compilation" if is_multi_src else "")
                or shot_catalog.get("detected_mode")
                or "chronological"
            ).strip().lower()
            nosub_subtype_str = str(
                beat.get("nosub_subtype") or shot_catalog.get("nosub_subtype") or ""
            ).strip().lower()
            require_forward_body = (
                detected_mode_str in ("chronological", "multi_compilation")
                or (detected_mode_str == "non_linear" and nosub_subtype_str == "process_transformation")
            )
            beat_role = str(beat.get("role") or "").strip().lower()
            if detected_mode_str == "multi_compilation":
                is_flash_forward_hook = (
                    beat_idx == 1
                    and target_src_id_p02 == "V1"
                    and ((beat_role == "hook") if (beat_role in VALID_BEAT_ROLES) else True)
                )
            else:
                is_flash_forward_hook = (
                    require_forward_body
                    and beat_idx <= 2
                    and ((beat_role == "hook") if (beat_role in VALID_BEAT_ROLES) else True)
                )

            min_floor_sec = (
                last_body_end_by_src.get(src_key_p02)
                if (require_forward_body and not is_flash_forward_hook)
                else None
            )
            # Smart ~20s Scene-Cut Guard: when consecutive beats on the same source reach >= 18.0s unbroken,
            # NEVER slice blindly mid-action (+3.0s). Instead snap cleanly to the nearest genuine `hard_cut`
            # (or next shot_group boundary) when ample forward footage remains!
            dom_cur = domains.get(target_src_path_p02)
            rem_tail_est = sum(float(bx.get("audio_duration_sec") or 0.0) for bx in beats[beat_idx - 1:])
            cur_core_s = float(first_sh.get("clean_start", first_sh.get("start") or 0.0))
            if (
                min_floor_sec is not None
                and unbroken_run_by_src.get(src_key_p02, 0.0) >= 18.0
                and dom_cur is not None
                and (dom_cur.usable_max_end - min_floor_sec) >= rem_tail_est * 1.18 + 4.5
            ):
                if cur_core_s >= min_floor_sec + 1.5:
                    # Beat's own AI-selected shot already jumps cleanly to a new moment — honor it without extra skip
                    pass
                else:
                    # Find nearest genuine hard_cut ahead (1.5s..14.0s skip) so the jump lands on a real scene cut
                    hard_cut_cands = sorted(
                        float(sh_c.get("clean_start", sh_c.get("start") or 0.0))
                        for sh_c in same_src_shots
                        if str(sh_c.get("boundary_type") or "").strip().lower() == "hard_cut"
                        and (min_floor_sec + 1.5) <= float(sh_c.get("clean_start", sh_c.get("start") or 0.0)) <= (min_floor_sec + 14.0)
                        and (dom_cur.usable_max_end - float(sh_c.get("clean_start", sh_c.get("start") or 0.0))) >= rem_tail_est * 1.05
                    )
                    if hard_cut_cands:
                        min_floor_sec = round(hard_cut_cands[0], 3)
                    else:
                        # Fallback: snap to start of next distinct shot_group (natural content transition)
                        cur_gid = shot_to_group.get(str(first_sh.get("shot_id") or ""))
                        next_grp_cands = sorted(
                            float(sh_c.get("clean_start", sh_c.get("start") or 0.0))
                            for sh_c in same_src_shots
                            if shot_to_group.get(str(sh_c.get("shot_id") or "")) not in (None, cur_gid)
                            and float(sh_c.get("clean_start", sh_c.get("start") or 0.0)) >= (min_floor_sec + 1.5)
                            and (dom_cur.usable_max_end - float(sh_c.get("clean_start", sh_c.get("start") or 0.0))) >= rem_tail_est * 1.05
                        )
                        if next_grp_cands:
                            min_floor_sec = round(next_grp_cands[0], 3)
            reserved_later: set[str] = set()
            reserved_iv_by_src: dict[tuple[str, str], list[tuple[float, float]]] = {}
            next_ceil_candidates: list[float] = []

            # Flash-forward Hook (Beat 1) is explicitly meant to preview a future climax shot:
            # NEVER block Beat 1 Hook with future body beats' reservations!
            if not is_flash_forward_hook:
                for later_b in beats[beat_idx:]:
                    l_sids = [
                        str(sid) for sid in (later_b.get("shot_ids") or [])
                        if str(sid) in shot_map and str(shot_map[str(sid)].get("source_video") or "") == target_src_path_p02
                    ]
                    l_sids = [sid for sid in l_sids if sid not in pref_ids]
                    if not l_sids:
                        continue
                    l_starts = [float(shot_map[sid].get("clean_start", shot_map[sid].get("start") or 0.0)) for sid in l_sids]
                    l_ends = [float(shot_map[sid].get("clean_end", shot_map[sid].get("end") or 0.0)) for sid in l_sids]
                    l_lo, l_hi = min(l_starts), max(l_ends)
                    l_need = max(1.8, float(later_b.get("audio_duration_sec") or 4.0) * 0.85)
                    if require_forward_body and (l_hi - l_lo) > l_need + 1.4:
                        res_lo = round(max(l_lo, l_hi - max(2.4, l_need * 1.06)), 3)
                    else:
                        res_lo = round(l_lo, 3)
                    reserved_iv_by_src.setdefault(src_key_p02, []).append((res_lo, round(l_hi, 3)))
                    for sid in l_sids:
                        if float(shot_map[sid].get("clean_end", shot_map[sid].get("end") or 0.0)) > res_lo + 0.35:
                            reserved_later.add(sid)
                    if require_forward_body and res_lo >= max(cur_core_s, min_floor_sec or 0.0) + 0.6:
                        next_ceil_candidates.append(res_lo)

            eff_ceil: float | None = None
            if next_ceil_candidates:
                cand_ceil = min(next_ceil_candidates)
                eff_ref_lo = max(cur_core_s, min_floor_sec or 0.0)
                if cand_ceil >= eff_ref_lo + max(1.6, need_dur * 0.65):
                    eff_ceil = cand_ceil

            used_by_src: dict[tuple[str, str], list[tuple[float, float]]] = {}
            for _u_src, _u_s, _u_e in used_intervals:
                if _u_src == target_src_path_p02:
                    used_by_src.setdefault(src_key_p02, []).append((_u_s, _u_e))
            if not is_flash_forward_hook:
                for _h_src, _h_sid, _h_s, _h_e in hook_intervals:
                    # Never let a short Hook tease steal the centerpiece climax/payoff shot from the main body!
                    if beat_role in ("climax", "payoff") and (_h_e - _h_s) <= 6.5:
                        continue
                    if _h_src == target_src_path_p02 and _h_sid not in pref_ids:
                        used_by_src.setdefault(src_key_p02, []).append((_h_s, _h_e))

            beat_group_ids_p02 = sorted({shot_to_group[sid] for sid in pref_ids if sid in shot_to_group})
            same_grp_p02 = [
                s for gid in beat_group_ids_p02 for s in group_to_shots.get(gid, [])
                if str(s["shot_id"]) in same_src_ids
            ]

            preserve_hook_order = False
            if is_flash_forward_hook and len(pref_ids) >= 2:
                # Only split Hook into 2 separate slots when the 2 requested shots are genuinely separate scenes (> 3s apart);
                # otherwise play ONE smooth unbroken climax hook centered on pref_ids[0]!
                s_a = shot_map[pref_ids[0]]
                s_b = shot_map[pref_ids[1]]
                gap_ab = max(
                    float(s_a.get("start") or 0.0) - float(s_b.get("end") or 0.0),
                    float(s_b.get("start") or 0.0) - float(s_a.get("end") or 0.0),
                )
                if gap_ab <= 3.0:
                    pref_ids = [pref_ids[0]]
                else:
                    preserve_hook_order = True
            # Prefer 1 smooth unbroken clip per Beat on single-link Review AI (avoid chopping 1 scene into 2 jumpy slices)
            prefer_max_segs = 1 if (not is_multi_src and not preserve_hook_order and need_dur <= 18.0) else 2
            solve_res = solve_beat_clips(
                assigned_shot_ids=pref_ids,
                same_group_shots=same_grp_p02,
                same_src_shots=same_src_shots,
                need_dur=need_dur,
                used_intervals_by_src=used_by_src,
                policy=SolvePolicy(
                    min_video_speed=0.78,
                    max_video_speed=1.20,
                    max_segments_per_beat=prefer_max_segs,
                    min_segment_sec=min_seg_sec,
                    preserve_assigned_order=preserve_hook_order,
                ),
                min_src_start_sec=min_floor_sec,
                reserved_shot_ids=reserved_later,
                reserved_intervals_by_src=reserved_iv_by_src,
                domain_by_src=domains,
                max_forward_ceiling_sec=eff_ceil,
            )

            if not solve_res.feasible:
                solve_res = solve_beat_clips(
                    assigned_shot_ids=pref_ids,
                    same_group_shots=same_grp_p02,
                    same_src_shots=same_src_shots,
                    need_dur=need_dur,
                    used_intervals_by_src=used_by_src,
                    policy=SolvePolicy(
                        min_video_speed=0.75,
                        max_video_speed=1.22,
                        max_segments_per_beat=2,
                        min_segment_sec=min_seg_sec,
                    ),
                    min_src_start_sec=min_floor_sec,
                    reserved_shot_ids=set(),
                    domain_by_src=domains,
                )

            if solve_res.feasible and solve_res.segments:
                planned_shots = []
                for seg in solve_res.segments:
                    seg_has_txt = (
                        self.segment_has_visible_text(seg.source_path, seg.src_start, seg.src_end)
                        if beat_mirror
                        else False
                    )
                    eff_seg_mirror = False if seg_has_txt else beat_mirror
                    eff_seg_zoom = (
                        round(max(1.04, self.rng.uniform(z_min, z_max)), 3)
                        if (beat_mirror and seg_has_txt)
                        else round(self.rng.uniform(z_min, z_max), 3)
                    )
                    planned_shots.append({
                        "shot_id": seg.shot_id,
                        "covered_shot_ids": list(seg.covered_shot_ids),
                        "source_id": seg.source_id,
                        "source_hash": seg.source_hash,
                        "source_video": seg.source_path,
                        "src_start": seg.src_start,
                        "src_end": seg.src_end,
                        "out_duration": seg.out_duration,
                        "speed": seg.speed,
                        "match_level": seg.match_level,
                        "zoom": eff_seg_zoom,
                        "mirror": eff_seg_mirror,
                    })
                if is_flash_forward_hook:
                    for seg in solve_res.segments:
                        hook_intervals.append((seg.source_path, seg.shot_id, seg.src_start, seg.src_end))
                else:
                    for seg in solve_res.segments:
                        used_intervals.append((seg.source_path, seg.src_start, seg.src_end))
                        seg_key = (seg.source_id, seg.source_hash)
                        prev_e_run = last_body_end_by_src.get(seg_key)
                        seg_len = max(0.0, seg.src_end - seg.src_start)
                        if prev_e_run is not None and 0.0 <= (seg.src_start - prev_e_run) <= 1.2:
                            unbroken_run_by_src[seg_key] = unbroken_run_by_src.get(seg_key, 0.0) + seg_len
                        else:
                            unbroken_run_by_src[seg_key] = seg_len
                        if seg.src_end > (prev_e_run or 0.0):
                            last_body_end_by_src[seg_key] = seg.src_end
                        used_shot_ids.update(seg.covered_shot_ids)
                entry = dict(beat)
                entry["planned_shots"] = planned_shots
                planned_beats.append(entry)
                continue

            # === DOMAIN-LOCKED CLEAN REBALANCER (ZERO PHANTOM WINDOWS, ZERO FORBIDDEN OVERLAP!) ===
            dom = domains.get(target_src_path_p02)
            clean_spans = list(dom.clean_spans) if (dom and dom.clean_spans) else [
                (
                    round(float(same_src_shots[0].get("start") or 0.0) + 0.04, 3),
                    round(max(0.5, float(same_src_shots[-1].get("end") or 1.0) - 0.04), 3),
                )
            ]
            clean_ceil = clean_spans[-1][1]
            cur_used_src = [(_s, _e) for (_p, _s, _e) in used_intervals if _p == target_src_path_p02]

            donor_chain: list[dict[str, Any]] = []
            for pb in reversed(planned_beats):
                pb_role = str(pb.get("role") or "").strip().lower()
                pb_is_hook = pb_role == "hook" and len(donor_chain) == len(planned_beats) - 1
                pb_ps = pb.get("planned_shots") or []
                if pb_is_hook or not pb_ps or str(pb_ps[-1].get("source_video") or "") != target_src_path_p02:
                    break
                donor_chain.append(pb)
                if len(donor_chain) >= 14:
                    break
            donor_chain.reverse()

            rebalanced_ok = False
            if donor_chain:
                for k_donors in range(1, len(donor_chain) + 1):
                    sub_donors = donor_chain[-k_donors:]
                    pool_lo = float(sub_donors[0]["planned_shots"][0]["src_start"])
                    for cs, ce in clean_spans:
                        if cs <= pool_lo <= ce + 0.05:
                            other_used = [
                                (us, ue) for us, ue in cur_used_src
                                if ue <= pool_lo + 0.05
                            ]
                            prev_u_end = max((ue for _us, ue in other_used), default=cs)
                            bwd_floor = max(cs, prev_u_end, pool_lo - max(6.0, need_dur))
                            if pool_lo - bwd_floor >= 0.25:
                                pool_lo = round(bwd_floor, 3)
                            break

                    pool_pieces = dom.clip_interval(pool_lo, clean_ceil, min_len=0.40) if dom else [(pool_lo, clean_ceil)]
                    total_clean_pool = sum(pe - ps for ps, pe in pool_pieces)
                    group_beats_all = sub_donors + [beat]
                    total_audio_need = sum(float(b_it.get("audio_duration_sec") or 0.0) for b_it in group_beats_all)
                    req_spd = total_clean_pool / max(0.2, total_audio_need)
                    min_donor_spd = 0.78 if (k_donors == 1 and len(donor_chain) > 1) else 0.62

                    if pool_pieces and req_spd >= min_donor_spd:
                        alloc_cursor_idx = 0
                        alloc_cursor_t = pool_pieces[0][0]

                        def _take_clean_amount(want_src: float) -> list[tuple[float, float]]:
                            nonlocal alloc_cursor_idx, alloc_cursor_t
                            taken: list[tuple[float, float]] = []
                            rem_w = want_src
                            while rem_w > 0.04 and alloc_cursor_idx < len(pool_pieces):
                                ps_i, pe_i = pool_pieces[alloc_cursor_idx]
                                s_cur = max(ps_i, alloc_cursor_t)
                                avail_i = pe_i - s_cur
                                if avail_i <= 0.04:
                                    alloc_cursor_idx += 1
                                    if alloc_cursor_idx < len(pool_pieces):
                                        alloc_cursor_t = pool_pieces[alloc_cursor_idx][0]
                                    continue
                                step_take = min(avail_i, rem_w)
                                e_cur = round(s_cur + step_take, 3)
                                if e_cur - s_cur >= 0.25:
                                    taken.append((round(s_cur, 3), e_cur))
                                rem_w -= step_take
                                alloc_cursor_t = e_cur
                                if pe_i - e_cur <= 0.05:
                                    alloc_cursor_idx += 1
                                    if alloc_cursor_idx < len(pool_pieces):
                                        alloc_cursor_t = pool_pieces[alloc_cursor_idx][0]
                            return taken

                        new_plans_for_group: list[list[dict[str, Any]]] = []
                        valid_partition = True
                        for idx_gb, gb in enumerate(group_beats_all):
                            gb_dur = float(gb.get("audio_duration_sec") or 0.0)
                            used_so_far = sum(
                                float(x["src_end"]) - float(x["src_start"])
                                for prev_l in new_plans_for_group
                                for x in prev_l
                            )
                            gb_want_src = (
                                (total_clean_pool - used_so_far)
                                if idx_gb == len(group_beats_all) - 1
                                else round(total_clean_pool * (gb_dur / max(0.2, total_audio_need)), 3)
                            )
                            slices = _take_clean_amount(max(0.35, gb_want_src))
                            if not slices:
                                valid_partition = False
                                break
                            tot_sl = sum(b_e - b_s for b_s, b_e in slices)
                            rem_out = round(gb_dur, 3)
                            gb_segs: list[dict[str, Any]] = []
                            for sl_i, (sl_s, sl_e) in enumerate(slices):
                                sl_len = max(0.2, sl_e - sl_s)
                                sl_out = round(rem_out, 3) if sl_i == len(slices) - 1 else max(0.2, round(gb_dur * (sl_len / max(0.2, tot_sl)), 3))
                                rem_out = round(rem_out - sl_out, 3)
                                sl_spd = round(max(0.55, min(1.38, sl_len / max(0.2, sl_out))), 3)
                                cov_ids = [
                                    str(sh_x["shot_id"]) for sh_x in same_src_shots
                                    if float(sh_x.get("end") or 0.0) > sl_s + 0.15 and float(sh_x.get("start") or 0.0) < sl_e - 0.15
                                ]
                                primary_sid = cov_ids[0] if cov_ids else str(first_sh["shot_id"])
                                sl_has_txt = (
                                    self.segment_has_visible_text(target_src_path_p02, sl_s, sl_e)
                                    if beat_mirror
                                    else False
                                )
                                gb_segs.append({
                                    "shot_id": primary_sid,
                                    "covered_shot_ids": cov_ids,
                                    "source_id": target_src_id_p02,
                                    "source_hash": target_src_hash_p02,
                                    "source_video": target_src_path_p02,
                                    "src_start": sl_s,
                                    "src_end": sl_e,
                                    "out_duration": sl_out,
                                    "speed": sl_spd,
                                    "match_level": "exact" if (set(cov_ids) & set(gb.get("shot_ids") or [])) else "same_group",
                                    "zoom": round(max(1.04, self.rng.uniform(z_min, z_max)), 3) if (beat_mirror and sl_has_txt) else round(self.rng.uniform(z_min, z_max), 3),
                                    "mirror": False if sl_has_txt else beat_mirror,
                                })
                            new_plans_for_group.append(gb_segs)

                        if valid_partition and len(new_plans_for_group) == len(group_beats_all):
                            used_intervals = [
                                u for u in used_intervals
                                if not (u[0] == target_src_path_p02 and u[2] > pool_lo + 0.02)
                            ]
                            for d_beat, d_segs in zip(sub_donors, new_plans_for_group[:-1]):
                                d_beat["planned_shots"] = d_segs
                                for sg in d_segs:
                                    used_intervals.append((target_src_path_p02, sg["src_start"], sg["src_end"]))
                                    used_shot_ids.update(sg.get("covered_shot_ids") or [sg["shot_id"]])
                            cur_segs = new_plans_for_group[-1]
                            for sg in cur_segs:
                                used_intervals.append((target_src_path_p02, sg["src_start"], sg["src_end"]))
                                used_shot_ids.update(sg.get("covered_shot_ids") or [sg["shot_id"]])
                            last_body_end_by_src[src_key_p02] = cur_segs[-1]["src_end"]
                            entry = dict(beat)
                            entry["planned_shots"] = cur_segs
                            planned_beats.append(entry)
                            rebalanced_ok = True
                            break

            if rebalanced_ok:
                continue

            # Tier B: Clean Unused Span Picker strictly inside ValidMediaDomain (NEVER jumping backwards when require_forward_body=True!)
            free_clean: list[tuple[float, float]] = []
            for cs, ce in clean_spans:
                eff_cs = max(cs, min_floor_sec) if min_floor_sec is not None else cs
                if ce - eff_cs >= 0.45:
                    free_clean.extend(_subtract_used(eff_cs, ce, cur_used_src, min_piece=0.45))
            if not free_clean and min_floor_sec is not None and require_forward_body:
                # Hold near the forward frontier rather than leaping backwards to 0:00 stencil/early shots!
                tail_floor = max(0.0, clean_ceil - max(4.0, need_dur * 1.15))
                for cs, ce in clean_spans:
                    eff_cs = max(cs, tail_floor)
                    if ce - eff_cs >= 0.35:
                        free_clean.append((round(eff_cs, 3), round(ce, 3)))
            if not free_clean:
                for cs, ce in clean_spans:
                    free_clean.extend(_subtract_used(cs, ce, cur_used_src, min_piece=0.45))
            if not free_clean:
                free_clean = list(clean_spans)

            best_clean = min(
                free_clean,
                key=lambda iv: (0 if (iv[1] - iv[0]) >= need_dur * 0.70 else 1, abs(iv[0] - cur_core_s)),
            )
            b_lo, b_hi = best_clean
            avail_len = max(0.35, b_hi - b_lo)
            take_len = min(avail_len, max(0.35, need_dur))
            win_s = round(b_lo, 3)
            win_e = round(min(b_hi, win_s + take_len), 3)
            spd_b = round(max(0.55, min(1.35, (win_e - win_s) / max(0.2, need_dur))), 3)
            eff_out_b = round(min(need_dur, (win_e - win_s) / spd_b), 3)
            cov_b = [
                str(sh_x["shot_id"]) for sh_x in same_src_shots
                if float(sh_x.get("end") or 0.0) > win_s + 0.15 and float(sh_x.get("start") or 0.0) < win_e - 0.15
            ]
            primary_b = cov_b[0] if cov_b else str(first_sh["shot_id"])
            seg_fallback = {
                "shot_id": primary_b,
                "covered_shot_ids": cov_b,
                "source_id": target_src_id_p02,
                "source_hash": target_src_hash_p02,
                "source_video": target_src_path_p02,
                "src_start": win_s,
                "src_end": win_e,
                "out_duration": eff_out_b,
                "speed": spd_b,
                "match_level": "exact" if (set(cov_b) & set(pref_ids)) else "fallback_same_src",
                "zoom": round(self.rng.uniform(z_min, z_max), 3),
                "mirror": beat_mirror,
            }
            used_intervals.append((target_src_path_p02, win_s, win_e))
            if not is_flash_forward_hook and win_e > last_body_end_by_src.get(src_key_p02, 0.0):
                last_body_end_by_src[src_key_p02] = win_e
            entry = dict(beat)
            entry["planned_shots"] = [seg_fallback]
            planned_beats.append(entry)

        # Final Hard Preflight Invariant Check: 0.000s forbidden overlap & exact playback duration sufficiency
        for pb in planned_beats:
            for ps in pb.get("planned_shots") or []:
                sv = str(ps.get("source_video") or "")
                dom_v = domains.get(sv)
                s_val = float(ps["src_start"])
                e_val = float(ps["src_end"])
                if dom_v is not None and dom_v.overlaps_forbidden(s_val, e_val, tol=0.01):
                    clipped_v = dom_v.clip_interval(s_val, e_val, min_len=0.25) or list(dom_v.clean_spans[-1:])
                    if clipped_v:
                        ps["src_start"], ps["src_end"] = clipped_v[0][0], clipped_v[0][1]
                        s_val, e_val = ps["src_start"], ps["src_end"]
                s_dur = max(0.2, e_val - s_val)
                o_dur = max(0.2, float(ps.get("out_duration") or s_dur))
                if s_dur / max(0.2, float(ps.get("speed") or 1.0)) < o_dur - 0.05:
                    ps["speed"] = round(max(0.50, min(1.40, s_dur / o_dur)), 3)
                    ps["out_duration"] = round(min(o_dur, s_dur / ps["speed"]), 3)

        return planned_beats

    def plan_timeline(
        self,
        beats: list[dict[str, Any]],
        source_duration: float,
        proxy_or_src: str,
        unusable_ranges: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Plan exact visual shots for every Beat so visual duration == voice duration."""
        scenes, raw_cuts = _detect_scene_boundaries(proxy_or_src, source_duration)
        blocked: list[tuple[float, float]] = []
        for r in unusable_ranges or []:
            try:
                bs, be = float(r.get("start", 0)), float(r.get("end", 0))
                if be > bs:
                    blocked.append((bs, be))
            except Exception:
                pass

        ed_cfg = self.form.get("editing") or {}
        min_shot = max(1.2, float(ed_cfg.get("min_shot_sec", 2.4)))
        max_shot = max(min_shot + 0.5, float(ed_cfg.get("max_shot_sec", 4.5)))
        z_min = float(ed_cfg.get("zoom_min", 1.03))
        z_max = float(ed_cfg.get("zoom_max", 1.06))
        sp_min = float(ed_cfg.get("speed_jitter_min", 1.02))
        sp_max = float(ed_cfg.get("speed_jitter_max", 1.06))
        mirror_prob = float(ed_cfg.get("mirror_probability", 0.25))

        used_intervals: list[tuple[float, float]] = []
        planned_beats: list[dict[str, Any]] = []

        for beat_idx, beat in enumerate(beats, start=1):
            is_opening_hook_beat = (beat_idx == 1)
            need_dur = float(beat.get("audio_duration_sec") or 0.0)
            if need_dur <= 0.05:
                continue

            sr = beat.get("source_range") or [0.0, source_duration]
            w_start = max(0.0, min(source_duration - 1.0, float(sr[0])))
            w_end = max(w_start + 1.0, min(source_duration, float(sr[1])))

            # Gather candidate sub-scenes inside [w_start, w_end]; expand outward if footage is shorter than voice
            candidates: list[tuple[float, float]] = []
            for pad in (0.0, 12.0, 30.0, 60.0, source_duration):
                a = max(0.0, w_start - pad)
                b = min(source_duration, w_end + pad)
                pool: list[tuple[float, float]] = []
                for sc_s, sc_e in scenes:
                    if sc_e <= a or sc_s >= b:
                        continue
                    cs, ce = max(a, sc_s), min(b, sc_e)
                    for clean_s, clean_e in _subtract_blocked(cs, ce, blocked):
                        pool.append((clean_s, clean_e))
                if not pool:
                    pool = _subtract_blocked(a, b, blocked) or [(a, b)]

                # Prefer unused segments first, then allow reuse if needed
                fresh = [seg for seg in pool if not _overlaps_any(seg[0], seg[1], used_intervals)]
                ordered = fresh + [seg for seg in pool if seg not in fresh]
                total_avail = sum(e - s for s, e in ordered)
                candidates = ordered
                if total_avail >= need_dur * 1.12 or pad >= source_duration:
                    break

            # Determine clean number of shots so we NEVER create jarring <1.8s flicker cuts
            if need_dur <= max_shot:
                n_shots = 1
            else:
                ideal_shot = (min_shot + max_shot) / 2.0
                n_shots = max(2, int(round(need_dur / ideal_shot)))
                while n_shots > 1 and (need_dur / n_shots) < max(2.0, min_shot * 0.85):
                    n_shots -= 1

            # Split [w_start, w_end] into n_shots chronological buckets so visual progresses
            # from start -> middle -> end of the Beat's range (no lag behind narration!)
            span = max(need_dur, w_end - w_start)
            bucket_len = span / n_shots
            shots: list[dict[str, Any]] = []
            remaining = need_dur
            min_cursor = w_start

            for k in range(n_shots):
                target_out = remaining if k == n_shots - 1 else round(need_dur / n_shots, 3)
                if target_out <= 0.05:
                    continue

                speed = round(self.rng.uniform(sp_min, sp_max), 3)
                need_src = target_out * speed

                # Target chronological bucket for shot k
                b_start = max(min_cursor, w_start + k * bucket_len)
                b_end = min(source_duration, max(b_start + need_src + 0.5, w_start + (k + 1) * bucket_len))

                # Pick the cleanest scene segment in or nearest this bucket that fits `need_src`
                best_seg: tuple[float, float] | None = None
                for seg_s, seg_e in candidates:
                    if seg_e <= b_start or seg_s >= b_end:
                        continue
                    cs = max(seg_s, b_start)
                    ce = min(seg_e, source_duration)
                    if ce - cs >= need_src * 0.92:
                        best_seg = (cs, min(ce, cs + need_src))
                        break

                if best_seg is None:
                    # Fallback: find any clean candidate segment >= min_cursor with enough length
                    for seg_s, seg_e in candidates:
                        cs = max(seg_s, min_cursor)
                        if seg_e - cs >= need_src * 0.9:
                            best_seg = (cs, min(seg_e, cs + need_src))
                            break

                if best_seg is None:
                    # Final fallback: clamp cleanly within source_duration around b_start
                    cs = max(0.0, min(source_duration - need_src, b_start))
                    ce = min(source_duration, cs + need_src)
                    if ce - cs < 0.3:
                        continue
                    best_seg = (cs, ce)

                src_s, src_e = best_seg
                src_s, src_e = _snap_shot_away_from_flash_cuts(src_s, src_e, raw_cuts, source_duration)
                actual_src_len = max(0.2, src_e - src_s)
                if actual_src_len < need_src * 0.98 or actual_src_len > need_src * 1.02:
                    # Gently adapt speed rather than leaving a gap or cutting awkwardly
                    speed = round(max(0.85, min(1.18, actual_src_len / target_out)), 3)

                shots.append({
                    "src_start": round(src_s, 3),
                    "src_end": round(src_e, 3),
                    "out_duration": round(target_out, 3),
                    "speed": speed,
                    "zoom": round(self.rng.uniform(z_min, z_max), 3),
                    "mirror": beat_mirror,
                })
                used_intervals.append((src_s, src_e))
                min_cursor = src_e
                remaining = max(0.0, remaining - target_out)

            entry = dict(beat)
            entry["planned_shots"] = shots
            planned_beats.append(entry)

        return planned_beats

    @staticmethod
    def _probe_video_dimensions(video_path: str) -> tuple[int, int]:
        """Probe (width, height) of a video file via ffprobe, honoring rotation metadata."""
        if not video_path or not os.path.isfile(video_path):
            return (0, 0)
        try:
            import json as _json
            res = subprocess.run(
                [
                    "ffprobe", "-v", "error",
                    "-select_streams", "v:0",
                    "-show_entries", "stream=width,height:stream_tags=rotate:stream_side_data=rotation",
                    "-of", "json",
                    str(video_path),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                creationflags=CREATE_NO_WINDOW,
            )
            data = _json.loads(res.stdout or "{}")
            streams = data.get("streams") or []
            if not streams:
                return (0, 0)
            st = streams[0]
            w = int(st.get("width") or 0)
            h = int(st.get("height") or 0)
            rot = 0
            tags = st.get("tags") or {}
            if tags.get("rotate"):
                rot = int(float(tags["rotate"]))
            for sd in (st.get("side_data_list") or []):
                if isinstance(sd, dict) and sd.get("rotation") is not None:
                    rot = int(float(sd["rotation"]))
            if abs(rot) % 180 == 90:
                w, h = h, w
            return (w, h)
        except Exception:
            return (0, 0)

    def _resolve_native_canvas(self, source_video: str, shot_catalog: dict[str, Any] | None = None) -> None:
        """Auto-match canvas size to source video orientation so Shorts (9:16) are never cropped."""
        candidate_paths: list[str] = []
        if shot_catalog and isinstance(shot_catalog.get("shots"), list):
            for s in shot_catalog["shots"]:
                sv = str(s.get("source_video") or "").strip()
                if sv and sv not in candidate_paths and os.path.isfile(sv):
                    candidate_paths.append(sv)
        if not candidate_paths and source_video and os.path.isfile(source_video):
            candidate_paths.append(source_video)

        dims = [self._probe_video_dimensions(p) for p in candidate_paths]
        dims = [(w, h) for w, h in dims if w > 0 and h > 0]
        if not dims:
            return

        vertical_dims = [(w, h) for w, h in dims if h > w]
        horizontal_dims = [(w, h) for w, h in dims if w >= h]

        if len(vertical_dims) > len(horizontal_dims):
            # Vertical Shorts / 9:16 source(s): preserve vertical native canvas (e.g., 1080x1920)
            target_w, target_h = max(vertical_dims, key=lambda d: d[0] * d[1])
            if target_h > 1920:
                scale = 1920.0 / target_h
                target_w = int(round(target_w * scale))
                target_h = 1920
            self.width = max(320, target_w - (target_w % 2))
            self.height = max(320, target_h - (target_h % 2))
            logger.info("📐 [Khung Gốc Nguyên Bản] Video dọc (Shorts) → Giữ nguyên %dx%d (tắt cắt khung hình)", self.width, self.height)
        elif horizontal_dims:
            target_w, target_h = max(horizontal_dims, key=lambda d: d[0] * d[1])
            if target_w > 1920:
                scale = 1920.0 / target_w
                target_w = 1920
                target_h = int(round(target_h * scale))
            self.width = max(320, target_w - (target_w % 2))
            self.height = max(320, target_h - (target_h % 2))
            if vertical_dims:
                logger.info("📐 [Khung Gốc Nguyên Bản] Gộp ngang + dọc → Chuẩn hóa %dx%d (giữ nguyên toàn khung, không cắt)", self.width, self.height)
            else:
                logger.info("📐 [Khung Gốc Nguyên Bản] Video ngang → Giữ nguyên %dx%d (tắt cắt khung hình)", self.width, self.height)

    def _build_canvas_filter(self, zoom: float, mirror: bool, speed: float, out_dur: float) -> str:
        """Build FFmpeg video filter preserving full original frame (never crops away vertical Shorts or mixed ratios)."""
        canvas = self.form.get("canvas") or {}
        w = int(self.width or canvas.get("width", 1920))
        h = int(self.height or canvas.get("height", 1080))
        fps = int(self.fps or canvas.get("fps", 30))
        fit_mode = str(canvas.get("fit_mode", "preserve")).lower()
        blur_sigma = int(canvas.get("blur_bg_sigma", 28))
        crop_box = canvas.get("crop_box")

        parts: list[str] = []
        if abs(speed - 1.0) > 0.005:
            parts.append(f"setpts=PTS/{speed:.4f}")
        else:
            parts.append("setpts=PTS-STARTPTS")

        # Optional normalized crop_box [x, y, cw, ch]
        if isinstance(crop_box, (list, tuple)) and len(crop_box) == 4:
            cx, cy, cw, ch = [float(v) for v in crop_box]
            parts.append(f"crop=iw*{cw:.4f}:ih*{ch:.4f}:iw*{cx:.4f}:ih*{cy:.4f}")

        if mirror:
            parts.append("hflip")

        if fit_mode == "blur_bg":
            # Split into blurred background + full uncropped foreground
            base_chain = ",".join(parts)
            return (
                f"{base_chain},split=2[bg_in][fg_in];"
                f"[bg_in]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},gblur=sigma={blur_sigma}[bg];"
                f"[fg_in]scale={w}:{h}:force_original_aspect_ratio=decrease[fg];"
                f"[bg][fg]overlay=(W-w)/2:(H-h)/2,fps={fps},trim=duration={out_dur:.3f},setpts=PTS-STARTPTS,format=yuv420p"
            )

        # Default: preserve full original frame (no destructive crop; exact 1:1 when source matches WxH,
        # clean letterbox/pillarbox when mixing horizontal & vertical clips in the same compilation)
        parts.append(f"scale={w}:{h}:force_original_aspect_ratio=decrease")
        parts.append(f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:black")

        parts.append(f"fps={fps}")
        parts.append(f"trim=duration={out_dur:.3f}")
        parts.append("setpts=PTS-STARTPTS")
        parts.append("format=yuv420p")
        return ",".join(parts)

    def _build_color_and_mask_filters(self) -> list[str]:
        """Build Form color grading (CapCut filters + LUT) and blur masks."""
        filters: list[str] = []
        canvas = self.form.get("canvas") or {}
        w = int(self.width or canvas.get("width", 1920))
        h = int(self.height or canvas.get("height", 1080))

        # CapCut color adjustments
        color_cfg = self.form.get("color") or {}
        adjust = color_cfg.get("adjust") or {}
        try:
            adj_f = capcut_filters.build_adjust_filters(adjust)
            if adj_f:
                if isinstance(adj_f, list):
                    filters.extend([f for f in adj_f if f])
                elif isinstance(adj_f, str):
                    filters.append(adj_f)
        except Exception:
            pass

        lut_path = str(color_cfg.get("lut_path") or "").strip()
        if lut_path and os.path.isfile(lut_path):
            filters.append(f"lut3d='{_ffmpeg_escape_path(lut_path)}'")

        # Optional rectangular blur masks (to hide burned-in competitor logos/subs)
        for m in canvas.get("blur_masks") or []:
            if not isinstance(m, dict):
                continue
            mx = max(0, int(round(float(m.get("x", 0)) * w)))
            my = max(0, int(round(float(m.get("y", 0)) * h)))
            mw = max(8, min(w - mx, int(round(float(m.get("w", 0.1)) * w))))
            mh = max(8, min(h - my, int(round(float(m.get("h", 0.1)) * h))))
            filters.append(f"delogo=x={mx}:y={my}:w={mw}:h={mh}:show=0")

        return filters

    def _write_ass_from_srt(self, srt_path: Path, ass_path: Path) -> None:
        """Convert SRT to styled ASS honoring Form typography & proper BGR hex colors."""
        sub_cfg = self.form.get("subtitles") or {}
        canvas = self.form.get("canvas") or {}
        w = int(self.width or canvas.get("width", 1920))
        h = int(self.height or canvas.get("height", 1080))

        font_name = str(sub_cfg.get("font_name") or "Segoe UI")
        font_size = int(sub_cfg.get("font_size") or 44)
        primary_ass = hex_to_ass_color(str(sub_cfg.get("primary_hex") or "#FFFFFF"))
        outline_ass = hex_to_ass_color(str(sub_cfg.get("outline_hex") or "#000000"))
        outline_w = int(sub_cfg.get("outline_width") or 3)
        margin_v = int(sub_cfg.get("margin_v") or 54)

        from review_engine.story_comprehension_engine import parse_srt_cues

        cues = parse_srt_cues(srt_path)
        header = (
            "[Script Info]\n"
            "ScriptType: v4.00+\n"
            f"PlayResX: {w}\n"
            f"PlayResY: {h}\n"
            "WrapStyle: 2\n"
            "ScaledBorderAndShadow: yes\n\n"
            "[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
            "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding\n"
            f"Style: Default,{font_name},{font_size},{primary_ass},&H000000FF,{outline_ass},&H64000000,"
            f"-1,0,0,0,100,100,0,0,1,{outline_w},1,2,48,48,{margin_v},1\n\n"
            "[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        )

        def _ass_ts(sec: float) -> str:
            cs_total = max(0, int(round(sec * 100)))
            hh = cs_total // 360000
            mm = (cs_total % 360000) // 6000
            ss = (cs_total % 6000) // 100
            cs = cs_total % 100
            return f"{hh}:{mm:02d}:{ss:02d}.{cs:02d}"

        lines = [header]
        for c in cues:
            txt = c["text"].replace("\n", "\\N")
            lines.append(f"Dialogue: 0,{_ass_ts(c['start'])},{_ass_ts(c['end'])},Default,,0,0,0,,{txt}")

        ass_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _encoder_args(self) -> list[str]:
        enc = self.hw.get("encoder") or "libx264"
        if enc == "h264_nvenc":
            return ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "21", "-pix_fmt", "yuv420p"]
        if enc == "h264_qsv":
            return ["-c:v", "h264_qsv", "-global_quality", "22", "-pix_fmt", "yuv420p"]
        if enc == "h264_amf":
            return ["-c:v", "h264_amf", "-quality", "balanced", "-pix_fmt", "yuv420p"]
        return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]

    def _render_single_shot(
        self,
        source_video: str,
        shot: dict[str, Any],
        out_mp4: Path,
        keep_original_audio: bool = False,
    ) -> None:
        eff_src = str(shot.get("source_video") or "") or source_video
        src_s = float(shot["src_start"])
        src_e = float(shot["src_end"])
        src_dur = max(0.2, src_e - src_s)
        spd = float(shot.get("speed", 1.0))
        vf = self._build_canvas_filter(
            zoom=float(shot.get("zoom", 1.04)),
            mirror=bool(shot.get("mirror", False)),
            speed=spd,
            out_dur=float(shot["out_duration"]),
        )
        uses_complex = ";" in vf
        audio_args: list[str]
        if keep_original_audio:
            # FFmpeg forbids `-af` together with `-filter_complex`, so only apply `atempo` on simple `-vf` chains
            a_flt = f"atempo={max(0.5, min(2.0, spd)):.4f}" if (not uses_complex and abs(spd - 1.0) > 0.005) else ""
            audio_args = (["-af", a_flt] if a_flt else []) + ["-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "128k"]
        else:
            audio_args = ["-an"]

        cmd = ["ffmpeg", "-y", "-ss", f"{src_s:.3f}", "-t", f"{src_dur:.3f}", "-i", eff_src]
        if uses_complex:
            cmd += ["-filter_complex", f"[0:v]{vf}[vout]", "-map", "[vout]"]
            if keep_original_audio:
                cmd += ["-map", "0:a?"]
        else:
            cmd += ["-vf", vf]
            if keep_original_audio:
                cmd += ["-map", "0:v:0", "-map", "0:a?"]
        cmd += audio_args + self._encoder_args() + [str(out_mp4)]
        try:
            _run_ffmpeg(cmd, label="render_shot")
        except Exception:
            # Fallback to CPU libx264 if GPU encoder fails mid-run
            cmd_cpu = ["ffmpeg", "-y", "-ss", f"{src_s:.3f}", "-t", f"{src_dur:.3f}", "-i", eff_src]
            if uses_complex:
                cmd_cpu += ["-filter_complex", f"[0:v]{vf}[vout]", "-map", "[vout]"]
                if keep_original_audio:
                    cmd_cpu += ["-map", "0:a?"]
            else:
                cmd_cpu += ["-vf", vf]
                if keep_original_audio:
                    cmd_cpu += ["-map", "0:v:0", "-map", "0:a?"]
            cmd_cpu += audio_args + ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", str(out_mp4)]
            _run_ffmpeg(cmd_cpu, label="render_shot_cpu")

    def _render_original_insert(self, source_video: str, start: float, end: float, out_mp4: Path, mirror: bool = False) -> None:
        dur = max(0.5, end - start)
        vf = self._build_canvas_filter(zoom=1.02, mirror=bool(mirror), speed=1.0, out_dur=dur)
        uses_complex = ";" in vf
        cmd = ["ffmpeg", "-y", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", source_video]
        if uses_complex:
            cmd += ["-filter_complex", f"[0:v]{vf}[vout]", "-map", "[vout]", "-map", "0:a?"]
        else:
            cmd += ["-vf", vf]
        cmd += self._encoder_args() + ["-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k", str(out_mp4)]
        _run_ffmpeg(cmd, label="render_original_insert")

    def render(
        self,
        source_video: str,
        proxy_video: str,
        beats: list[dict[str, Any]],
        source_duration: float,
        job_dir: str | Path,
        output_mp4: str | Path,
        unusable_ranges: list[dict[str, Any]] | None = None,
        shot_catalog: dict[str, Any] | None = None,
        shot_groups: list[dict[str, Any]] | None = None,
        unusable_shot_ids: list[str] | None = None,
        avoid_shot_ids: list[str] | None = None,
        cold_open_hook: dict[str, Any] | None = None,
        ambient_bed: bool = False,
        ambient_volume_db: float = -18.0,
        final_speed: float = 1.0,
        final_volume_pct: float = 100.0,
        keep_original_audio: bool = False,
        original_audio_volume_pct: float = 15.0,
        frame_transform: dict[str, Any] | None = None,
        skip_master_mp4: bool = False,
    ) -> dict[str, Any]:
        """Full Beat-Locked 1:1 edit & master export (supports Cold Open Hook, Ambient Bed & CapCut segments)."""
        job_path = Path(job_dir)
        seg_dir = job_path / "render_segments"
        seg_dir.mkdir(parents=True, exist_ok=True)

        # Auto-match native orientation/resolution of source video(s) — never crop vertical Shorts!
        self._resolve_native_canvas(source_video, shot_catalog=shot_catalog)

        if shot_catalog and shot_catalog.get("shots"):
            logger.info("🎬 Đang ghép Atomic Shots khớp 1:1 (Bản #%d | Zero-Flash Cut)...", self.variant_index)
            planned = self.plan_timeline_from_catalog(
                beats=beats,
                shot_catalog=shot_catalog,
                unusable_shot_ids=unusable_shot_ids,
                avoid_shot_ids=avoid_shot_ids,
                shot_groups=shot_groups,
                proxy_video=proxy_video or source_video,
                final_speed=final_speed,
            )
        else:
            logger.info("🎬 Đang lập lịch cắt ghép khớp 1:1 theo từng Beat giọng đọc...")
            planned = self.plan_timeline(
                beats=beats,
                source_duration=source_duration,
                proxy_or_src=proxy_video or source_video,
                unusable_ranges=unusable_ranges,
            )
        atomic_write_json(job_path / "beat_edit_plan.json", planned)

        from review_engine.timeline_solver import build_valid_media_domains
        render_domains = (
            build_valid_media_domains(
                [s for s in (shot_catalog.get("shots") or []) if isinstance(s, dict)],
                unusable_shot_ids=set(str(x) for x in (unusable_shot_ids or []) if x),
            )
            if shot_catalog and shot_catalog.get("shots")
            else {}
        )
        ed_cfg_r = self.form.get("editing") or {}
        m_prob_r = 0.30 if self.random_mirror else float(ed_cfg_r.get("mirror_probability", 0.0))

        concat_entries: list[Path] = []
        segment_manifest: list[dict[str, Any]] = []
        running_master_cursor = 0.0

        # Optional Cold Open Original Hook at 00:00 (strictly domain-clipped & mirror-consistent)
        if isinstance(cold_open_hook, dict) and cold_open_hook.get("enabled"):
            h_s = float(cold_open_hook.get("start") or 0.0)
            h_e = float(cold_open_hook.get("end") or 0.0)
            h_src = str(cold_open_hook.get("source_video") or "") or source_video
            dom_h = render_domains.get(h_src) or render_domains.get("")
            if dom_h is not None:
                h_clips = dom_h.clip_interval(h_s, h_e, min_len=1.5)
                if h_clips:
                    h_s, h_e = h_clips[0]
                else:
                    h_e = h_s
            if h_e - h_s >= 1.5:
                hook_mp4 = seg_dir / "000_cold_open_hook.mp4"
                self._render_original_insert(h_src, h_s, h_e, hook_mp4, mirror=self._get_source_mirror(h_src, m_prob_r))
                h_dur = probe_audio_duration(hook_mp4) or (h_e - h_s)
                concat_entries.append(hook_mp4)
                segment_manifest.append({
                    "kind": "hook",
                    "video_path": str(hook_mp4),
                    "audio_path": "",
                    "has_embedded_audio": True,
                    "duration_sec": round(h_dur, 3),
                })
                running_master_cursor += h_dur

        for beat in planned:
            b_idx = int(beat.get("beat_index", 0))
            shots = beat.get("planned_shots") or []
            if not shots:
                continue

            shot_files: list[Path] = []
            for s_idx, sh in enumerate(shots, start=1):
                sp = seg_dir / f"b{b_idx:03d}_s{s_idx:02d}.mp4"
                self._render_single_shot(source_video, sh, sp, keep_original_audio=bool(keep_original_audio))
                shot_files.append(sp)

            beat_vid = seg_dir / f"beat_{b_idx:03d}_vid.mp4"
            if len(shot_files) == 1:
                beat_vid = shot_files[0]
            else:
                lst = seg_dir / f"beat_{b_idx:03d}.txt"
                lst.write_text(
                    "\n".join(f"file '{str(p.resolve()).replace(chr(39), chr(39)*2)}'" for p in shot_files),
                    encoding="utf-8",
                )
                _run_ffmpeg(
                    ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(beat_vid)],
                    label=f"concat_beat_{b_idx}",
                )

            # Mux Beat visual with Beat's exact voice audio (+ optional original audio bed)
            beat_mux = seg_dir / f"beat_{b_idx:03d}_mux.mp4"
            orig_vol_linear = round(max(0.0, min(1.0, float(original_audio_volume_pct or 0.0) / 100.0)), 3)
            if keep_original_audio and orig_vol_linear > 0.005:
                try:
                    _run_ffmpeg(
                        [
                            "ffmpeg", "-y",
                            "-i", str(beat_vid),
                            "-i", str(beat["audio_path"]),
                            "-filter_complex",
                            f"[1:a]volume=1.0[v];[0:a]volume={orig_vol_linear:.3f}[orig];[v][orig]amix=inputs=2:duration=first:dropout_transition=1[aout]",
                            "-map", "0:v:0", "-map", "[aout]",
                            "-c:v", "copy", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
                            "-shortest",
                            str(beat_mux),
                        ],
                        label=f"mux_beat_orig_{b_idx}",
                    )
                except Exception:
                    # Source clip had no audio stream -> cleanly fall back to voice-only mux
                    _run_ffmpeg(
                        [
                            "ffmpeg", "-y",
                            "-i", str(beat_vid),
                            "-i", str(beat["audio_path"]),
                            "-map", "0:v:0", "-map", "1:a:0",
                            "-c:v", "copy", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
                            "-shortest",
                            str(beat_mux),
                        ],
                        label=f"mux_beat_fallback_{b_idx}",
                    )
            elif ambient_bed and shots:
                # Extract original audio slice of first shot as gentle ambient bed
                amb_s = float(shots[0]["src_start"])
                amb_dur = float(beat["audio_duration_sec"])
                amb_src = str(shots[0].get("source_video") or "") or source_video
                _run_ffmpeg(
                    [
                        "ffmpeg", "-y",
                        "-i", str(beat_vid),
                        "-i", str(beat["audio_path"]),
                        "-ss", f"{amb_s:.3f}", "-t", f"{amb_dur:.3f}", "-i", amb_src,
                        "-filter_complex",
                        f"[1:a]volume=1.0[v];[2:a]volume={ambient_volume_db:.1f}dB[amb];[v][amb]amix=inputs=2:duration=first:dropout_transition=1[aout]",
                        "-map", "0:v:0", "-map", "[aout]",
                        "-c:v", "copy", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
                        "-shortest",
                        str(beat_mux),
                    ],
                    label=f"mux_beat_amb_{b_idx}",
                )
            else:
                _run_ffmpeg(
                    [
                        "ffmpeg", "-y",
                        "-i", str(beat_vid),
                        "-i", str(beat["audio_path"]),
                        "-map", "0:v:0", "-map", "1:a:0",
                        "-c:v", "copy", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
                        "-shortest",
                        str(beat_mux),
                    ],
                    label=f"mux_beat_{b_idx}",
                )
            mux_dur = probe_audio_duration(beat_mux) or float(beat["audio_duration_sec"])
            beat["timeline_start"] = round(running_master_cursor, 3)
            beat["timeline_end"] = round(running_master_cursor + mux_dur, 3)
            running_master_cursor += mux_dur

            concat_entries.append(beat_mux)
            segment_manifest.append({
                "kind": "beat",
                "beat_index": b_idx,
                "video_path": str(beat_vid),
                "audio_path": str(beat["audio_path"]),
                "has_embedded_audio": bool(keep_original_audio and orig_vol_linear > 0.005),
                "embedded_audio_volume": orig_vol_linear if (keep_original_audio and orig_vol_linear > 0.005) else 0.0,
                "duration_sec": round(mux_dur, 3),
            })

            ins = beat.get("original_insert") or {}
            if ins.get("enabled") and float(ins.get("end", 0)) > float(ins.get("start", 0)):
                i_s = float(ins["start"])
                i_e = float(ins["end"])
                ins_src = str(ins.get("source_video") or "") or source_video
                dom_i = render_domains.get(ins_src) or render_domains.get("")
                if dom_i is not None:
                    i_clips = dom_i.clip_interval(i_s, i_e, min_len=1.2)
                    if i_clips:
                        i_s, i_e = i_clips[0]
                    else:
                        i_e = i_s
                beat_min_src = min((float(s["src_start"]) for s in shots), default=0.0)
                if i_s < beat_min_src - 2.0:
                    logger.info("🛡️ [Insert Causal Guard] Bỏ qua original_insert Beat #%d (nhảy lùi %.1fs < %.1fs).", b_idx, i_s, beat_min_src)
                    ins["enabled"] = False
                elif i_e - i_s >= 1.2:
                    ins_mp4 = seg_dir / f"beat_{b_idx:03d}_insert.mp4"
                    self._render_original_insert(ins_src, i_s, i_e, ins_mp4, mirror=self._get_source_mirror(ins_src, m_prob_r))
                    i_dur = probe_audio_duration(ins_mp4) or (i_e - i_s)
                    running_master_cursor += i_dur
                    concat_entries.append(ins_mp4)
                    segment_manifest.append({
                        "kind": "insert",
                        "beat_index": b_idx,
                        "video_path": str(ins_mp4),
                        "audio_path": "",
                        "has_embedded_audio": True,
                        "duration_sec": round(i_dur, 3),
                    })

        if not concat_entries:
            raise RuntimeError("Không có đoạn Beat nào được dựng để xuất video.")

        # Concatenate all muxed beats into master timeline
        master_list = seg_dir / "master_concat.txt"
        master_list.write_text(
            "\n".join(f"file '{str(p.resolve()).replace(chr(39), chr(39)*2)}'" for p in concat_entries),
            encoding="utf-8",
        )
        raw_master = job_path / "master_raw.mp4"
        _run_ffmpeg(
            [
                "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(master_list),
                "-c:v", "copy",
                "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
                str(raw_master),
            ],
            label="concat_master",
        )

        # Keep internal SRT in temp job_dir ONLY (do NOT clutter output/<video_folder>/ with .srt!)
        sub_cfg = self.form.get("subtitles") or {}
        out_mp4_path = Path(output_mp4)
        out_mp4_path.parent.mkdir(parents=True, exist_ok=True)
        srt_path = job_path / "review.srt"

        eff_speed = max(0.5, min(2.0, float(final_speed or 1.0)))
        eff_vol_pct = max(10.0, min(1000.0, float(final_volume_pct if final_volume_pct is not None else 100.0)))
        has_speed = abs(eff_speed - 1.0) > 0.005
        has_vol = abs(eff_vol_pct - 100.0) > 0.5

        # Assign per-clip random playback_speed (±8% around config final_speed, e.g. 1.20x -> 1.10x..1.30x)
        # so every cut/beat in CapCut PC has natural organic speed variation (matching Thu Gọn Gốc & Phóng Sự 50/50!)
        for _seg in segment_manifest:
            _seg["playback_speed"] = round(max(0.85, min(1.55, eff_speed * random.uniform(0.92, 1.08))), 2)

        if has_speed:
            # Scale SRT beat timelines by 1/eff_speed so subtitles stay 100% locked to the final sped-up video!
            scaled_planned: list[dict[str, Any]] = []
            for b in planned:
                nb = dict(b)
                nb["timeline_start"] = round(float(b.get("timeline_start", 0.0)) / eff_speed, 3)
                nb["timeline_end"] = round(float(b.get("timeline_end", 0.0)) / eff_speed, 3)
                scaled_planned.append(nb)
            write_beats_srt(scaled_planned, srt_path, max_chars=int(sub_cfg.get("max_chars_per_line", 52)))
        else:
            write_beats_srt(planned, srt_path, max_chars=int(sub_cfg.get("max_chars_per_line", 52)))

        ass_path = job_path / "review.ass"
        if sub_cfg.get("burn_in", True):
            self._write_ass_from_srt(srt_path, ass_path)

        # Final packaging pass: Post-Render Speed + Color grading + Blur Masks + Frame Transform + Burn ASS + BGM + -14 LUFS + Anti-Clip Limiter
        from studios.frame_studio import compute_base_fit, normalize_frame_transform

        ft = normalize_frame_transform(frame_transform)
        has_custom_frame = bool(isinstance(frame_transform, dict) and frame_transform) and (
            ft["canvas_w"] != self.width
            or ft["canvas_h"] != self.height
            or abs(ft["scale_x"] - 100.0) > 0.2
            or abs(ft["scale_y"] - 100.0) > 0.2
            or abs(ft["pos_x"]) > 0.5
            or abs(ft["pos_y"]) > 0.5
            or abs(ft["rotation"]) > 0.1
            or ft["flip_h"]
            or ft["flip_v"]
        )

        vf_pre: list[str] = []
        if has_speed:
            vf_pre.append(f"setpts=PTS/{eff_speed:.4f},fps={self.fps}")
        vf_pre.extend(self._build_color_and_mask_filters())

        ass_filter = f"ass='{_ffmpeg_escape_path(ass_path)}'" if (sub_cfg.get("burn_in", True) and ass_path.is_file()) else ""

        audio_cfg = self.form.get("audio") or {}
        target_lufs = float(audio_cfg.get("target_lufs", -14.0))
        bgm_enabled = bool(audio_cfg.get("bgm_enabled", True))
        bgm_vol_db = float(audio_cfg.get("bgm_volume_db", -22.0))

        total_dur = probe_audio_duration(raw_master)
        bgm_path = job_path / "bgm_bed.wav"
        has_bgm = False
        if (not skip_master_mp4) and bgm_enabled and total_dur > 2.0:
            try:
                AITransitionSoundDirector.generate_tension_bgm_bed(str(bgm_path), duration_sec=total_dur + 1.0)
                has_bgm = bgm_path.is_file()
            except Exception as exc:
                logger.warning("Không tạo được BGM bed (%s), xuất audio gốc sạch.", exc)

        # Anti-clipping soft-knee limiter (CapCut-style max volume without distortion!)
        # CRITICAL: loudnorm outputs 192 kHz internally; resample back to 48 kHz BEFORE atempo
        # so FFmpeg atempo never drifts or desyncs A/V!
        post_af_parts: list[str] = ["aresample=48000"]
        if has_speed:
            post_af_parts.append(f"atempo={eff_speed:.4f}")
            post_af_parts.append("asetpts=N/SR/TB")
        if has_vol:
            post_af_parts.append(f"volume={eff_vol_pct / 100.0:.3f}")
        post_af_parts.append("alimiter=limit=0.84:level=disabled:attack=3:release=50")
        post_af_suffix = "," + ",".join(post_af_parts)

        if has_speed or has_vol or has_custom_frame:
            logger.info(
                "⚡ Hậu kỳ tổng thể: Khung %s (%dx%d) | Tốc độ %.2fx | Âm lượng %.0f%% (chống vỡ tiếng)",
                ft["ratio"],
                ft["canvas_w"],
                ft["canvas_h"],
                eff_speed,
                eff_vol_pct,
            )

        # Build video filter graph (supports arbitrary CapCut-style canvas ratio, scale X/Y, pos X/Y, rotation, flip, black/blur bg)
        v_graph_parts: list[str] = []
        v_map = "0:v:0"
        if has_custom_frame:
            cw, ch = int(ft["canvas_w"]), int(ft["canvas_h"])
            fit_w, fit_h = compute_base_fit(float(cw), float(ch), float(self.width), float(self.height))
            draw_w = max(2, int(round(fit_w * ft["scale_x"] / 100.0)) // 2 * 2)
            draw_h = max(2, int(round(fit_h * ft["scale_y"] / 100.0)) // 2 * 2)
            ox = int(round((cw - draw_w) / 2.0 + ft["pos_x"] / 2.0))
            oy = int(round((ch - draw_h) / 2.0 - ft["pos_y"] / 2.0))

            pre_chain = ",".join(vf_pre) if vf_pre else "null"
            fg_ops = [f"scale={draw_w}:{draw_h}"]
            if ft["flip_h"]:
                fg_ops.append("hflip")
            if ft["flip_v"]:
                fg_ops.append("vflip")
            if abs(ft["rotation"]) > 0.1:
                import math as _m
                rad = ft["rotation"] * _m.pi / 180.0
                fg_ops.append(f"format=rgba,rotate={rad:.5f}:c=none:ow=rotw(iw):oh=roth(ih)")

            if ft["bg_mode"] == "blur":
                v_graph_parts.append(f"[0:v]{pre_chain},split=2[vbgsrc][vfgsrc]")
                v_graph_parts.append(f"[vbgsrc]scale={cw}:{ch}:force_original_aspect_ratio=increase,crop={cw}:{ch},boxblur=20:2[vbg]")
                v_graph_parts.append(f"[vfgsrc]{','.join(fg_ops)}[vfg]")
            else:
                v_graph_parts.append(f"color=c=black:s={cw}x{ch}:r={self.fps}[vbg]")
                v_graph_parts.append(f"[0:v]{pre_chain},{','.join(fg_ops)}[vfg]")

            post_comp = f",{ass_filter}" if ass_filter else ""
            v_graph_parts.append(f"[vbg][vfg]overlay=x={ox}:y={oy}:shortest=1{post_comp},format=yuv420p[vout]")
            v_map = "[vout]"
        else:
            vf_all = list(vf_pre) + ([ass_filter] if ass_filter else [])
            if vf_all:
                v_graph_parts.append(f"[0:v]{','.join(vf_all)}[vout]")
                v_map = "[vout]"

        # Stage A: Clean audio-only master (loudnorm + optional BGM + 48kHz + atempo + volume + anti-clip limiter)
        # When `skip_master_mp4` (CapCut PC mode), apply each segment's OWN random `playback_speed` so
        # GPU Whisper word-aligned captions stay 100% synced with CapCut PC's per-clip random speeds!
        master_audio_m4a = job_path / "master_audio_post.m4a"
        if skip_master_mp4 and len(concat_entries) == len(segment_manifest) and segment_manifest:
            per_seg_wavs: list[Path] = []
            for _si, (_ce, _sm) in enumerate(zip(concat_entries, segment_manifest), start=1):
                _sp = float(_sm.get("playback_speed") or eff_speed)
                _sw = seg_dir / f"whisp_seg_{_si:03d}.wav"
                _at = f"atempo={_sp:.4f}," if abs(_sp - 1.0) > 0.005 else ""
                _run_ffmpeg(
                    [
                        "ffmpeg", "-y", "-i", str(_ce), "-vn",
                        "-af", f"aresample=48000,{_at}aresample=16000",
                        "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(_sw),
                    ],
                    label=f"whisp_seg_{_si}",
                )
                per_seg_wavs.append(_sw)
            _wlst = seg_dir / "whisp_concat.txt"
            _wlst.write_text(
                "\n".join(f"file '{str(p.resolve()).replace(chr(39), chr(39)*2)}'" for p in per_seg_wavs),
                encoding="utf-8",
            )
            _run_ffmpeg(
                [
                    "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(_wlst),
                    "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k", str(master_audio_m4a),
                ],
                label="final_master_audio_per_seg",
            )
        else:
            cmd_audio = ["ffmpeg", "-y", "-i", str(raw_master)]
            if has_bgm:
                cmd_audio += ["-i", str(bgm_path)]
                af = (
                    f"[0:a]loudnorm=I={target_lufs:.1f}:TP=-1.5:LRA=11[vox];"
                    f"[1:a]volume={bgm_vol_db:.1f}dB,atrim=0:{total_dur:.3f}[bgm];"
                    f"[vox][bgm]amix=inputs=2:duration=first:dropout_transition=2{post_af_suffix}[aout]"
                )
                cmd_audio += ["-vn", "-filter_complex", af, "-map", "[aout]"]
            else:
                af = f"[0:a]loudnorm=I={target_lufs:.1f}:TP=-1.5:LRA=11{post_af_suffix}[aout]"
                cmd_audio += ["-vn", "-filter_complex", af, "-map", "[aout]"]
            cmd_audio += ["-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k", str(master_audio_m4a)]
            _run_ffmpeg(cmd_audio, label="final_master_audio")

        out_w = int(ft["canvas_w"]) if has_custom_frame else int(self.width)
        out_h = int(ft["canvas_h"]) if has_custom_frame else int(self.height)

        if skip_master_mp4:
            logger.info(
                "⚡ [Chế độ Nhanh CapCut PC] Đã bỏ qua bước render file MP4 tổng (%s) — tiết kiệm thời gian & ổ cứng!",
                out_mp4_path.name,
            )
            est_dur = round((total_dur or 0.0) / eff_speed, 3)
            qa_report = {
                "passed": True,
                "duration_sec": est_dur,
                "video_duration_sec": est_dur,
                "audio_duration_sec": probe_audio_duration(master_audio_m4a) or est_dur,
                "skipped_master_mp4": True,
            }
            measure_target = master_audio_m4a
        else:
            # Stage B: Clean GPU video master + stream-copy the pre-mastered 100%-synced audio
            cmd_final = ["ffmpeg", "-y", "-i", str(raw_master), "-i", str(master_audio_m4a)]
            if v_graph_parts:
                cmd_final += ["-filter_complex", ";".join(v_graph_parts), "-map", v_map, "-map", "1:a:0"]
            else:
                cmd_final += ["-map", "0:v:0", "-map", "1:a:0"]

            cmd_final += self._encoder_args() + [
                "-c:a", "copy",
                "-movflags", "+faststart",
                str(out_mp4_path),
            ]
            logger.info("🚀 Đang xuất video thành phẩm (%s)...", out_mp4_path.name)
            _run_ffmpeg(cmd_final, label="final_master")

            qa_report = self._run_post_render_qa(out_mp4_path, planned)
            measure_target = out_mp4_path

        # Save sidecar SRT + full QA JSON report right next to output MP4 for instant objective review!
        import shutil as _shutil
        out_srt_sidecar = out_mp4_path.with_suffix(".srt")
        if srt_path.is_file():
            try:
                _shutil.copy2(srt_path, out_srt_sidecar)
            except Exception as exc:
                logger.warning("⚠️ Không copy được file SRT sidecar: %s", exc)

        # Measure real audio mean/max dBFS via fast ffmpeg volumedetect (~0.3s)
        audio_stats: dict[str, Any] = {}
        try:
            vd_res = subprocess.run(
                ["ffmpeg", "-hide_banner", "-i", str(measure_target), "-vn", "-af", "volumedetect", "-f", "null", "-"],
                capture_output=True, text=True, timeout=25,
                creationflags=0x08000000 if os.name == "nt" else 0,
            )
            import re as _re
            m_mean = _re.search(r"mean_volume:\s*([-\d.]+)\s*dB", vd_res.stderr or "")
            m_max = _re.search(r"max_volume:\s*([-\d.]+)\s*dB", vd_res.stderr or "")
            if m_mean:
                audio_stats["mean_volume_db"] = float(m_mean.group(1))
            if m_max:
                audio_stats["max_volume_db"] = float(m_max.group(1))
        except Exception:
            pass

        app_ver = ""
        try:
            app_ver = str(json.loads((Path(__file__).resolve().parent.parent / "version.json").read_text(encoding="utf-8-sig")).get("version") or "")
        except Exception:
            pass

        out_qa_json = out_mp4_path.with_name(f"{out_mp4_path.stem}_qa.json")
        try:
            from review_engine.contracts import infer_source_id, make_source_hash
            from review_engine.narrative_policy import check_chronological_causality, check_repeated_beats, get_narrative_policy

            qa_pol = get_narrative_policy(str(shot_catalog.get("detected_mode") or "chronological"))
            policy_checks_obj: dict[str, Any] = {}
            try:
                policy_checks_obj = {
                    "narrative_mode": qa_pol.mode,
                    "causality_warnings": check_chronological_causality(planned, qa_pol),
                    "repetition_warnings": check_repeated_beats(planned),
                }
            except Exception as p_exc:
                policy_checks_obj = {"error": str(p_exc)}
            qa_bundle = {
                "app_version": app_ver,
                "output_mp4": str(out_mp4_path),
                "output_srt": str(out_srt_sidecar) if out_srt_sidecar.is_file() else str(srt_path),
                "qa": qa_report,
                "audio_stats": audio_stats,
                "policy_checks": policy_checks_obj,
                "render_settings": {
                    "resolution": f"{out_w}x{out_h}",
                    "has_burned_subs": bool(ass_filter),
                    "has_mirrored_shots": any(bool(s.get("mirror")) for b in planned for s in (b.get("planned_shots") or [])),
                    "final_speed": eff_speed,
                    "final_volume_pct": eff_vol_pct,
                },
                "beats_timeline": [
                    {
                        "beat_id": b.get("beat_id"),
                        "role": b.get("role", ""),
                        "section": b.get("section", ""),
                        "narration": b.get("narration", ""),
                        "new_info": b.get("new_info", ""),
                        "assigned_shot_ids": b.get("shot_ids") or [],
                        "planned_shots": [
                            {
                                "shot_id": s.get("shot_id"),
                                "covered_shot_ids": list(s.get("covered_shot_ids") or []),
                                "source_id": s.get("source_id") or infer_source_id(str(s.get("shot_id") or "")),
                                "source_hash": s.get("source_hash") or make_source_hash(str(s.get("source_video") or "")),
                                "source_video": Path(str(s.get("source_video") or "")).name,
                                "src_start": s.get("src_start"),
                                "src_end": s.get("src_end"),
                                "out_duration": s.get("out_duration"),
                                "speed": s.get("speed"),
                                "match_level": s.get("match_level"),
                                "mirror": bool(s.get("mirror", False)),
                            }
                            for s in (b.get("planned_shots") or [])
                        ],
                    }
                    for b in planned
                ],
            }
            out_qa_json.write_text(json.dumps(qa_bundle, ensure_ascii=False, indent=2), encoding="utf-8")
            logger.info("📄 [QA Report] Đã lưu bộ chấm điểm: %s + %s", out_srt_sidecar.name, out_qa_json.name)
        except Exception as exc:
            logger.warning("⚠️ Không lưu được báo cáo QA JSON: %s", exc)

        return {
            "output_mp4": "" if skip_master_mp4 else str(out_mp4_path),
            "whisper_audio_path": str(master_audio_m4a) if master_audio_m4a.is_file() else str(out_mp4_path),
            "srt_path": str(out_srt_sidecar) if out_srt_sidecar.is_file() else str(srt_path),
            "qa_json_path": str(out_qa_json) if out_qa_json.is_file() else "",
            "duration_sec": qa_report["duration_sec"],
            "beat_count": len(planned),
            "encoder": self.hw.get("encoder", "libx264"),
            "final_speed": eff_speed,
            "final_volume_pct": eff_vol_pct,
            "canvas_width": out_w,
            "canvas_height": out_h,
            "frame_transform": ft,
            "qa_report": qa_report,
            "segment_manifest": segment_manifest,
        }

    @staticmethod
    def _run_post_render_qa(out_mp4: Path, planned: list[dict[str, Any]]) -> dict[str, Any]:
        """Automated Post-Render QA verification (A/V sync, stream health, semantic shot match, zero-dup)."""
        import json as _json

        file_bytes = out_mp4.stat().st_size if out_mp4.is_file() else 0
        v_dur, a_dur = 0.0, 0.0
        has_video, has_audio = False, False
        try:
            res = subprocess.run(
                [
                    "ffprobe", "-v", "error",
                    "-show_entries", "stream=codec_type,duration",
                    "-of", "json",
                    str(out_mp4),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
                creationflags=CREATE_NO_WINDOW,
            )
            data = _json.loads(res.stdout or "{}")
            for st in data.get("streams") or []:
                ct = st.get("codec_type")
                d = float(st.get("duration") or 0.0)
                if ct == "video":
                    has_video = True
                    v_dur = max(v_dur, d)
                elif ct == "audio":
                    has_audio = True
                    a_dur = max(a_dur, d)
        except Exception:
            pass

        dur_sec = round(max(v_dur, a_dur) or probe_audio_duration(out_mp4), 2)
        av_drift = round(abs(v_dur - a_dur), 3) if (v_dur > 0 and a_dur > 0) else 0.0

        total_shots = 0
        matched_shots = 0
        fallback_beats: list[int] = []
        non_hook_intervals: list[tuple[float, float]] = []
        for idx, b in enumerate(planned, start=1):
            beat_has_fallback = False
            for s in b.get("planned_shots") or []:
                total_shots += 1
                ml = str(s.get("match_level") or "exact")
                if ml in ("exact", "same_group"):
                    matched_shots += 1
                else:
                    beat_has_fallback = True
                if idx >= 2:
                    non_hook_intervals.append((str(s.get("source_video") or ""), float(s.get("src_start", 0.0)), float(s.get("src_end", 0.0))))
            if beat_has_fallback:
                fallback_beats.append(int(b.get("beat_id") or idx))

        dup_overlaps = 0
        for i in range(len(non_hook_intervals)):
            s_i, a0, a1 = non_hook_intervals[i]
            for j in range(i + 1, len(non_hook_intervals)):
                s_j, b0, b1 = non_hook_intervals[j]
                if s_i == s_j and (min(a1, b1) - max(a0, b0) > 0.5):
                    dup_overlaps += 1

        match_pct = round((matched_shots / max(1, total_shots)) * 100.0, 1)
        ok_streams = has_video and has_audio and file_bytes > 50_000 and dur_sec > 2.0 and av_drift <= 0.6
        qa = {
            "passed": ok_streams and dup_overlaps == 0,
            "duration_sec": dur_sec,
            "video_dur": round(v_dur, 2),
            "audio_dur": round(a_dur, 2),
            "av_drift_sec": av_drift,
            "file_mb": round(file_bytes / (1024 * 1024), 2),
            "total_shots": total_shots,
            "semantic_match_pct": match_pct,
            "fallback_outside_beats": fallback_beats,
            "duplicate_overlaps": dup_overlaps,
        }
        status_icon = "✅" if qa["passed"] else "⚠️"
        fb_note = f" | Cần duyệt nhanh Beat: {fallback_beats[:6]}" if fallback_beats else ""
        logger.info(
            "%s [QA Kiểm Chứng] Khớp nội dung: %.0f%% (%d/%d cảnh) | Lệch hình–tiếng: %.2fs | Trùng cảnh: %d | File: %.1fs (%.1fMB)%s",
            status_icon,
            match_pct,
            matched_shots,
            total_shots,
            av_drift,
            dup_overlaps,
            dur_sec,
            qa["file_mb"],
            fb_note,
        )
        return qa
