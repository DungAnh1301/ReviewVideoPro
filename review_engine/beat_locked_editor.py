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
            out.extend(["libx264", "-preset", "veryfast", "-crf", "20"])
            continue
        if tok in ("-preset", "-cq", "-global_quality", "-quality") and i > enc_idx and i < enc_idx + 8:
            skip_next = True
            continue
        out.append(tok)
    return out


def _exec_proc_cancellable(cmd: list[str]) -> tuple[int, str, str]:
    cancel_manager.check_cancelled()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=CREATE_NO_WINDOW,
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

    def plan_timeline_from_catalog(
        self,
        beats: list[dict[str, Any]],
        shot_catalog: dict[str, Any],
        unusable_shot_ids: list[str] | None = None,
        avoid_shot_ids: list[str] | None = None,
        shot_groups: list[dict[str, Any]] | None = None,
        proxy_video: str = "",
    ) -> list[dict[str, Any]]:
        """Assemble exact Atomic Shots for each Beat with ZERO internal raw cuts & Pause-Aligned Cuts.

        Uses `variant_index` and `avoid_shot_ids` so every run from the same source video
        picks distinct shots and distinct slice positions (start / end / middle of long shots).
        """
        unusable_set = set(unusable_shot_ids or [])
        avoid_set = set(avoid_shot_ids or [])
        raw_catalog_shots = [s for s in (shot_catalog.get("shots") or []) if isinstance(s, dict)]
        unusable_intervals_by_src: dict[str, list[tuple[float, float]]] = {}
        source_max_end_by_src: dict[str, float] = {}
        for _rs in raw_catalog_shots:
            _sv = str(_rs.get("source_video") or "")
            _rs_s = float(_rs.get("start") or 0.0)
            _rs_e = float(_rs.get("end") or 0.0)
            if _rs_e > source_max_end_by_src.get(_sv, 0.0):
                source_max_end_by_src[_sv] = round(max(0.0, _rs_e - 0.04), 3)
            if (not _rs.get("usable")) or (str(_rs.get("shot_id") or "") in unusable_set):
                if _rs_e > _rs_s:
                    unusable_intervals_by_src.setdefault(_sv, []).append((_rs_s, _rs_e))

        all_shots = [s for s in raw_catalog_shots if s.get("usable") and s["shot_id"] not in unusable_set]
        if not all_shots:
            all_shots = [s for s in (shot_catalog.get("shots") or []) if s.get("usable")]
        shot_map = {s["shot_id"]: s for s in all_shots}
        ordered_ids = [s["shot_id"] for s in all_shots]
        id_to_idx = {sid: i for i, sid in enumerate(ordered_ids)}

        # Map each shot_id -> its semantic shot_group so replacements stay in the EXACT SAME scene/action!
        shot_to_group: dict[str, int] = {}
        group_to_shots: dict[int, list[dict[str, Any]]] = {}
        for g in shot_groups or []:
            if not isinstance(g, dict):
                continue
            gid = int(g.get("group_id") or 0)
            g_list = [shot_map[sid] for sid in (g.get("shot_ids") or []) if sid in shot_map]
            if gid and g_list:
                group_to_shots[gid] = g_list
                for s in g_list:
                    shot_to_group[s["shot_id"]] = gid

        ed_cfg = self.form.get("editing") or {}
        z_min = float(ed_cfg.get("zoom_min", 1.0))
        z_max = float(ed_cfg.get("zoom_max", 1.0))
        mirror_prob = 0.5 if self.random_mirror else float(ed_cfg.get("mirror_probability", 0.0))

        used_shot_ids: set[str] = set()
        # Keyed by (source_key, start, end) so V1 [30..35s] never falsely collides with V2 [30..35s]!
        used_intervals: list[tuple[str, float, float]] = []
        last_body_end_by_src: dict[tuple[str, str], float] = {}
        VALID_BEAT_ROLES = {"hook", "setup", "escalation", "climax", "payoff"}
        planned_beats: list[dict[str, Any]] = []

        # Reserve all MIDDLE original_insert intervals so they NEVER repeat with any regular Beat!
        # (Cold Open Hook at 00:00 and Beat 1 Opening Hook ARE allowed to reappear later in the climax.)
        for b in beats:
            ins = b.get("original_insert") or {}
            if isinstance(ins, dict) and ins.get("enabled"):
                i_s = float(ins.get("start") or 0.0)
                i_e = float(ins.get("end") or 0.0)
                i_src = str(ins.get("source_video") or "")
                if i_e - i_s >= 1.2:
                    used_intervals.append((i_src, i_s, i_e))

        def _overlaps_used(src_key: str, a: float, b: float) -> bool:
            for u_src, u_s, u_e in used_intervals:
                if u_src == src_key and (min(b, u_e) - max(a, u_s) > 0.45):
                    return True
            return False

        def _find_unused_slice(src_key: str, safe_s: float, safe_e: float, need: float) -> tuple[float, float] | None:
            """Find a non-overlapping [src_s, src_e] inside [safe_s, safe_e] so footage NEVER repeats!"""
            avail = safe_e - safe_s
            if avail < 0.8:
                return None
            # Try preferred variant anchor first (start / end / middle), then scan forward in 1.0s steps
            if avail >= need:
                slack = avail - need
                mode_slot = (self.variant_index - 1) % 3
                anchors = []
                if mode_slot == 0 or slack < 0.3:
                    anchors = [safe_s, safe_e - need, safe_s + slack * 0.5]
                elif mode_slot == 1:
                    anchors = [safe_e - need, safe_s, safe_s + slack * 0.5]
                else:
                    anchors = [safe_s + slack * 0.5, safe_s, safe_e - need]
                for anc in anchors:
                    s0 = round(max(safe_s, min(safe_e - need, anc)), 3)
                    e0 = round(s0 + need, 3)
                    if not _overlaps_used(src_key, s0, e0):
                        return s0, e0
                # Linear scan across the shot for any unused window of length `need`
                t = safe_s
                while t + need <= safe_e + 0.01:
                    s0 = round(t, 3)
                    e0 = round(min(safe_e, t + need), 3)
                    if not _overlaps_used(src_key, s0, e0):
                        return s0, e0
                    t += max(0.8, need * 0.35)
                return None
            else:
                if not _overlaps_used(src_key, safe_s, safe_e):
                    return safe_s, safe_e
                return None

        # Pre-compute shots reserved by LATER Beats so an earlier Beat NEVER steals a shot that a later Beat explicitly requested!
        future_reserved_by_idx: list[set[str]] = []
        for idx_i in range(len(beats)):
            res_set: set[str] = set()
            for later_b in beats[idx_i + 1:]:
                for sid in (later_b.get("shot_ids") or []):
                    if sid in shot_map:
                        res_set.add(sid)
            future_reserved_by_idx.append(res_set)

        for beat_idx, beat in enumerate(beats, start=1):
            is_opening_hook_beat = (beat_idx == 1)
            need_dur = float(beat.get("audio_duration_sec") or 0.0)
            if need_dur <= 0.05:
                continue

            pref_ids = [sid for sid in (beat.get("shot_ids") or []) if sid in shot_map]
            reserved_later = future_reserved_by_idx[beat_idx - 1] - set(pref_ids)
            # STRICT MULTI-SOURCE ISOLATION: Lock every shot/neighbor/filler in this Beat to the EXACT SAME source_video!
            # Prevents V1 Beats from ever bleeding into V2/V3/V4 clips!
            beat_src_video = str(shot_map[pref_ids[0]].get("source_video") or "") if pref_ids else ""
            same_src_shots = (
                [s for s in all_shots if str(s.get("source_video") or "") == beat_src_video]
                if beat_src_video
                else all_shots
            )
            if not same_src_shots:
                same_src_shots = all_shots
            same_src_ids = {s["shot_id"] for s in same_src_shots}

            # On variant >= 2, prioritize shots NOT used in previous runs first
            if self.variant_index > 1 and len(pref_ids) > 1:
                fresh_pref = [sid for sid in pref_ids if sid not in avoid_set]
                pref_ids = fresh_pref + [sid for sid in pref_ids if sid not in fresh_pref]

            cand_ids: list[str] = []
            for sid in pref_ids:
                if sid not in cand_ids and sid in same_src_ids:
                    cand_ids.append(sid)

            if cand_ids and cand_ids[-1] in id_to_idx:
                base_i = id_to_idx[cand_ids[-1]]
                # Strictly prefer immediate contiguous neighbors (+1,+2,-1) ONLY so Beat stays locked to its scene (never wanders +5 shots away!)
                neighbors_fwd: list[str] = []
                neighbors_bwd: list[str] = []
                for offset in (1, 2, -1):
                    ni = base_i + offset
                    if 0 <= ni < len(ordered_ids):
                        nsid = ordered_ids[ni]
                        if (
                            nsid in same_src_ids
                            and nsid not in cand_ids
                            and nsid not in used_shot_ids
                            and nsid not in reserved_later
                        ):
                            if offset > 0:
                                neighbors_fwd.append(nsid)
                            else:
                                neighbors_bwd.append(nsid)
                if self.variant_index > 1:
                    neighbors_fwd.sort(key=lambda sid: (1 if sid in avoid_set else 0))
                    neighbors_bwd.sort(key=lambda sid: (1 if sid in avoid_set else 0))
                cand_ids.extend(neighbors_fwd)
                cand_ids.extend(neighbors_bwd)
            if not cand_ids:
                cand_ids = (
                    [sid for sid in ordered_ids if sid in same_src_ids and sid not in used_shot_ids and sid not in reserved_later]
                    or [sid for sid in ordered_ids if sid in same_src_ids and sid not in used_shot_ids]
                    or [sid for sid in ordered_ids if sid in same_src_ids]
                    or list(ordered_ids)
                )

            first_sh = shot_map[cand_ids[0]]
            first_clean_dur = max(0.2, (first_sh["end"] - 0.04) - (first_sh["start"] + 0.04))
            beat_mirror = (self.rng.random() < mirror_prob) if mirror_prob > 0.0 else False

            # P0-2 Deterministic TimelineSolver:
            # 1) 1 continuous unbroken span covering required_evidence at 1.0x (or soft speed-fit >= 0.83x)
            # 2) Up to 2 separate segments from the EXACT SAME shot_group (causal order, NEVER min..max across gaps!)
            # 3) Explicitly tagged (source_id, source_hash, shot_id) end-to-end!
            from review_engine.contracts import infer_source_id, make_source_hash
            from review_engine.timeline_solver import SolvePolicy, solve_beat_clips

            beat_group_ids_p02 = sorted({shot_to_group[sid] for sid in pref_ids if sid in shot_to_group})
            same_grp_p02 = [
                s for gid in beat_group_ids_p02 for s in group_to_shots.get(gid, [])
                if s["shot_id"] in same_src_ids
            ]
            target_src_path_p02 = str(first_sh.get("source_video") or "")
            target_src_id_p02 = infer_source_id(first_sh["shot_id"], fallback="V1")
            target_src_hash_p02 = make_source_hash(target_src_path_p02)
            src_key_p02 = (target_src_id_p02, target_src_hash_p02)
            used_by_src: dict[tuple[str, str], list[tuple[float, float]]] = {}
            for _u_src, _u_s, _u_e in used_intervals:
                if _u_src == target_src_path_p02:
                    used_by_src.setdefault(src_key_p02, []).append((_u_s, _u_e))

            is_multi_src = any(
                str(s.get("shot_id") or "").startswith("V2_") for s in all_shots
            )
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
                # Sol R5 Video #2 contract: ONLY Beat 1 Hook of V1 is exempt from per-source forward monotonicity!
                is_flash_forward_hook = (
                    beat_idx == 1
                    and target_src_id_p02 == "V1"
                    and ((beat_role == "hook") if (beat_role in VALID_BEAT_ROLES) else True)
                )
            else:
                # Sol CRITICAL #4 fix: Hook exemption only allowed in opening Beats (beat_idx <= 2), never mid-body!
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

            solve_res = solve_beat_clips(
                assigned_shot_ids=pref_ids or [first_sh["shot_id"]],
                same_group_shots=same_grp_p02,
                same_src_shots=same_src_shots,
                need_dur=need_dur,
                used_intervals_by_src=used_by_src,
                policy=SolvePolicy(min_video_speed=0.83, max_video_speed=1.18, max_segments_per_beat=2),
                min_src_start_sec=min_floor_sec,
                reserved_shot_ids=reserved_later,
            )
            if solve_res.feasible and solve_res.segments:
                planned_shots = [
                    {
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
                        "zoom": round(self.rng.uniform(z_min, z_max), 3),
                        "mirror": beat_mirror,
                    }
                    for seg in solve_res.segments
                ]
                # Flash-forward Hook beats (role == "hook") tease a future climax/ending shot:
                # DO NOT add their intervals to `used_intervals` or advance `last_body_end_by_src`!
                if not is_flash_forward_hook:
                    for seg in solve_res.segments:
                        used_intervals.append((seg.source_path, seg.src_start, seg.src_end))
                        seg_key = (seg.source_id, seg.source_hash)
                        prev_end = last_body_end_by_src.get(seg_key, 0.0)
                        if seg.src_end > prev_end:
                            last_body_end_by_src[seg_key] = seg.src_end
                        used_shot_ids.update(seg.covered_shot_ids)
                entry = dict(beat)
                entry["planned_shots"] = planned_shots
                planned_beats.append(entry)
                continue

            # SOL-02 Guard: Enforce chronological floor even on legacy fallback path!
            if min_floor_sec is not None:
                fwd_cands = [sid for sid in cand_ids if float(shot_map[sid]["end"]) >= min_floor_sec + 0.4]
                if fwd_cands:
                    cand_ids = fwd_cands
                    if float(first_sh["end"]) < min_floor_sec + 0.4:
                        first_sh = shot_map[fwd_cands[0]]
                        first_clean_dur = max(0.2, (first_sh["end"] - 0.04) - max(first_sh["start"] + 0.04, min_floor_sec))
                else:
                    fwd_src = [s for s in same_src_shots if float(s["end"]) >= min_floor_sec + 0.4]
                    if fwd_src:
                        cand_ids = [s["shot_id"] for s in fwd_src]
                        first_sh = fwd_src[0]
                        first_clean_dur = max(0.2, (first_sh["end"] - 0.04) - max(first_sh["start"] + 0.04, min_floor_sec))

            chosen_shots_meta: list[dict[str, Any]] = []
            if first_clean_dur >= need_dur * 0.88 and need_dur <= 8.5:
                chosen_shots_meta = [first_sh]
            else:
                acc = 0.0
                for sid in cand_ids:
                    sh = shot_map[sid]
                    cd = max(0.2, (sh["end"] - 0.04) - (sh["start"] + 0.04))
                    if cd < 1.4:
                        continue
                    chosen_shots_meta.append(sh)
                    acc += cd
                    if acc >= need_dur * 0.92 and len(chosen_shots_meta) >= 1:
                        break
                    if len(chosen_shots_meta) >= 3:
                        break
                if not chosen_shots_meta:
                    chosen_shots_meta = [first_sh]

            # Keep cuts comfortable (max 2 shots/Beat so viewers never get dizzy from rapid-fire cuts!)
            # Prefer adding an extra shot from the SAME semantic shot_group first so visual stays 100% locked to narration!
            beat_pref_set = set(pref_ids)
            beat_group_ids = {shot_to_group[sid] for sid in pref_ids if sid in shot_to_group}
            same_group_pool = [
                s for gid in beat_group_ids for s in group_to_shots.get(gid, [])
                if s["shot_id"] in same_src_ids
            ]

            SPEED_MIN = 0.72  # Giảm tốc nhẹ tối đa 28% để giữ ĐÚNG cảnh được gán thay vì nhảy sang cảnh dự phòng!
            SPEED_MAX = 1.22  # Tăng tốc tối đa 22% khi cảnh hơi dài hơn lời đọc (giữ trọn hành động, không loạn nhịp)

            total_avail = sum(max(0.3, s["end"] - s["start"] - 0.08) for s in chosen_shots_meta)
            # Đảm bảo tổng thời lượng cảnh gốc >= need_dur * SPEED_MIN để KHÔNG BAO GIỜ bị đứng hình frame cuối!
            # KHÓA CỨNG: chỉ tìm cảnh bổ sung trong CÙNG VIDEO NGUỒN (same_src_shots), tuyệt đối không nhảy sang video khác!
            while total_avail < need_dur * SPEED_MIN and len(chosen_shots_meta) < 4 and chosen_shots_meta:
                last_sh = chosen_shots_meta[-1]
                cur_ids = {s["shot_id"] for s in chosen_shots_meta}
                # Priority 1: Unused & unreserved shot in the EXACT SAME semantic shot_group (same source video)
                cands_extra = [
                    s for s in same_group_pool
                    if s["shot_id"] not in cur_ids
                    and s["shot_id"] not in used_shot_ids
                    and s["shot_id"] not in reserved_later
                    and (s["end"] - s["start"]) >= max(1.6, (need_dur * SPEED_MIN - total_avail) * 0.7)
                ]
                if not cands_extra:
                    cands_extra = [
                        s for s in same_group_pool
                        if s["shot_id"] not in cur_ids
                        and s["shot_id"] not in used_shot_ids
                        and s["shot_id"] not in reserved_later
                        and (s["end"] - s["start"]) >= 1.2
                    ]
                # Priority 2: Unused & unreserved shot from the EXACT SAME source video (prefer FORWARD in time!)
                if not cands_extra:
                    cands_extra = [
                        s for s in same_src_shots
                        if s["shot_id"] not in cur_ids
                        and s["shot_id"] not in used_shot_ids
                        and s["shot_id"] not in reserved_later
                        and (s["end"] - s["start"]) >= 1.2
                    ]
                if not cands_extra:
                    break
                if cands_extra[0] in same_group_pool:
                    nxt = min(
                        cands_extra,
                        key=lambda s: (0 if s["start"] >= last_sh["end"] - 0.1 else 1, abs(s["start"] - last_sh["end"])),
                    )
                else:
                    nxt = min(
                        cands_extra,
                        key=lambda s: (0 if s["start"] >= last_sh["end"] - 0.1 else 1, abs(s["start"] - last_sh["end"])),
                    )
                chosen_shots_meta.append(nxt)
                total_avail += max(0.3, nxt["end"] - nxt["start"] - 0.08)

            # ALWAYS sort chosen shots chronologically inside the Beat so footage NEVER plays backwards!
            if len(chosen_shots_meta) > 1:
                chosen_shots_meta.sort(key=lambda s: float(s.get("start") or 0.0))

            # Split voice duration across chosen shots at real speech pauses (never cut mid-word!)
            target_durs = _find_voice_pause_splits(
                str(beat.get("audio_path") or ""),
                need_dur,
                len(chosen_shots_meta),
            )

            planned_shots: list[dict[str, Any]] = []
            # Giữ 1 chiều lật gương thống nhất trong cùng 1 Beat để không bị nháy trái/phải giữa câu nói
            # beat_mirror already computed once per Beat above
            for sh, t_out in zip(chosen_shots_meta, target_durs):
                safe_s = round(sh["start"] + 0.04, 3)
                safe_e = round(max(safe_s + 0.3, sh["end"] - 0.04), 3)
                chosen_sh = sh
                sh_src_key = str(sh.get("source_video") or "")
                sh_proxy = str(sh.get("proxy_video") or proxy_video or sh_src_key)

                # STRICT ONCE-ONLY RULE: any shot already shown in Beat 2..N is strictly forbidden from repeating!
                # (Only Cold Open Hook / Beat 1 Opening Hook is allowed to reappear once at its story climax.)
                if (not is_opening_hook_beat) and (sh["shot_id"] in used_shot_ids):
                    found = None
                elif is_opening_hook_beat and sh_proxy:
                    # For Beat 1 (Opening Hook): slice right onto the peak-motion window inside the shot!
                    found = _find_peak_motion_window(sh_proxy, safe_s, safe_e, t_out) or _find_unused_slice(sh_src_key, safe_s, safe_e, t_out)
                else:
                    found = _find_unused_slice(sh_src_key, safe_s, safe_e, t_out)

                # If this shot was ALREADY shown earlier, strictly prefer an UNUSED shot from the SAME shot_group first!
                match_level = "exact" if chosen_sh["shot_id"] in beat_pref_set else (
                    "same_group" if shot_to_group.get(chosen_sh["shot_id"]) in beat_group_ids else "fallback_outside"
                )
                if found is None:
                    # Tier 1: Unused & unreserved shot in the EXACT SAME semantic shot_group (prefer forward)
                    same_grp_unused = sorted(
                        [s for s in same_group_pool if s["shot_id"] not in used_shot_ids and s["shot_id"] not in reserved_later],
                        key=lambda s: (0 if s["start"] >= sh["start"] else 1, abs(s["start"] - sh["start"])),
                    )
                    for alt in same_grp_unused:
                        a_s = round(alt["start"] + 0.04, 3)
                        a_e = round(max(a_s + 0.3, alt["end"] - 0.04), 3)
                        alt_found = _find_unused_slice(str(alt.get("source_video") or ""), a_s, a_e, t_out)
                        if alt_found is not None:
                            chosen_sh = alt
                            found = alt_found
                            match_level = "same_group"
                            break

                    # Tier 2: Nearest unused & unreserved shot inside the EXACT SAME source video (prefer forward, NEVER cross into V2/V3!)
                    if found is None:
                        alt_pool = sorted(
                            [s for s in same_src_shots if s["shot_id"] not in used_shot_ids and s["shot_id"] not in reserved_later],
                            key=lambda s: (0 if s["start"] >= sh["start"] else 1, abs(s["start"] - sh["start"])),
                        )
                        for alt in alt_pool:
                            a_s = round(alt["start"] + 0.04, 3)
                            a_e = round(max(a_s + 0.3, alt["end"] - 0.04), 3)
                            alt_found = _find_unused_slice(str(alt.get("source_video") or ""), a_s, a_e, t_out)
                            if alt_found is not None:
                                chosen_sh = alt
                                found = alt_found
                                match_level = "fallback_same_src"
                                break
                    # Tier 3: Only if 100% of shots in this source video are exhausted (still stay in same_src_shots!)
                    if found is None:
                        for alt in sorted(same_src_shots, key=lambda s: abs(s["start"] - sh["start"])):
                            a_s = round(alt["start"] + 0.04, 3)
                            a_e = round(max(a_s + 0.3, alt["end"] - 0.04), 3)
                            alt_found = _find_unused_slice(str(alt.get("source_video") or ""), a_s, a_e, t_out)
                            if alt_found is not None:
                                chosen_sh = alt
                                found = alt_found
                                match_level = "fallback_same_src"
                                break

                if found is not None:
                    src_s, src_e = found
                else:
                    src_s, src_e = safe_s, round(min(safe_e, safe_s + t_out), 3)

                chosen_src_key = str(chosen_sh.get("source_video") or "")
                ch_safe_s = round(chosen_sh["start"] + 0.04, 3)
                ch_safe_e = round(max(ch_safe_s + 0.3, chosen_sh["end"] - 0.04), 3)
                full_shot_dur = max(0.2, ch_safe_e - ch_safe_s)
                actual_src_dur = max(0.2, src_e - src_s)

                # Bounded Speed-Fit [SPEED_MIN=0.78 .. SPEED_MAX=1.22]:
                # 1) Cảnh gốc dài hơn âm thanh 1 chút (<= +22%) → lấy trọn cả cảnh và tăng speed nhẹ để giữ trọn hành động!
                if (
                    abs(src_s - ch_safe_s) < 0.08
                    and t_out < full_shot_dur <= t_out * SPEED_MAX
                    and not _overlaps_used(chosen_src_key, ch_safe_s, ch_safe_e)
                ):
                    src_s, src_e = ch_safe_s, ch_safe_e
                    actual_src_dur = full_shot_dur
                    speed = round(min(SPEED_MAX, actual_src_dur / t_out), 3)
                    eff_out_dur = round(t_out, 3)
                # 2) Cảnh đủ hoặc dài hơn hẳn → cắt đúng nhịp 1.0x (không tua quá đà)
                elif actual_src_dur >= t_out - 0.04:
                    speed = 1.0
                    eff_out_dur = round(t_out, 3)
                # 3) Cảnh ngắn hơn âm thanh → giảm speed nhẹ trong [0.78..1.0] để khớp khít âm thanh, 0 đứng hình!
                else:
                    ratio = actual_src_dur / max(0.2, t_out)
                    if ratio >= SPEED_MIN:
                        speed = round(ratio, 3)
                        eff_out_dur = round(t_out, 3)
                    else:
                        # Giới hạn không làm chậm dưới 0.78x; cắt out_duration đúng bằng độ dài thực tế và chèn 1 cảnh đệm!
                        speed = SPEED_MIN
                        eff_out_dur = round(actual_src_dur / SPEED_MIN, 3)

                planned_shots.append({
                    "shot_id": chosen_sh["shot_id"],
                    "source_video": chosen_src_key,
                    "src_start": src_s,
                    "src_end": src_e,
                    "out_duration": eff_out_dur,
                    "speed": speed,
                    "match_level": match_level,
                    "zoom": round(self.rng.uniform(z_min, z_max), 3),
                    "mirror": beat_mirror,
                })
                used_shot_ids.add(chosen_sh["shot_id"])
                used_intervals.append((chosen_src_key, src_s, src_e))
                if not is_flash_forward_hook:
                    fb_src_key = (
                        infer_source_id(chosen_sh["shot_id"], fallback="V1"),
                        make_source_hash(chosen_src_key),
                    )
                    if src_e > last_body_end_by_src.get(fb_src_key, 0.0):
                        last_body_end_by_src[fb_src_key] = src_e

                # Anti-Freeze-Frame Guard: nếu sau khi giảm tới 0.78x vẫn còn hụt > 0.12s, chèn ngay 1 cảnh phụ CÙNG VIDEO NGUỒN!
                gap = round(t_out - eff_out_dur, 3)
                if gap > 0.12:
                    fill_pool = [
                        s for s in same_group_pool
                        if s["shot_id"] not in used_shot_ids
                        and s["shot_id"] not in reserved_later
                        and (min_floor_sec is None or float(s["end"]) >= min_floor_sec + 0.5)
                        and (s["end"] - s["start"]) >= max(0.9, gap * SPEED_MIN)
                    ] or [
                        s for s in same_src_shots
                        if s["shot_id"] not in used_shot_ids
                        and s["shot_id"] != chosen_sh["shot_id"]
                        and (min_floor_sec is None or float(s["end"]) >= min_floor_sec + 0.5)
                        and (s["end"] - s["start"]) >= max(0.9, gap * SPEED_MIN)
                    ] or [
                        s for s in same_src_shots
                        if s["shot_id"] not in used_shot_ids
                        and s["shot_id"] != chosen_sh["shot_id"]
                        and (min_floor_sec is None or float(s["end"]) >= min_floor_sec + 0.5)
                    ]
                    if fill_pool:
                        fsh = min(
                            fill_pool,
                            key=lambda s: (0 if s["start"] >= chosen_sh["end"] - 0.1 else 1, abs(s["start"] - chosen_sh["end"])),
                        )
                        f_s = round(fsh["start"] + 0.04, 3)
                        f_e = round(min(max(f_s + 0.3, fsh["end"] - 0.04), f_s + gap), 3)
                        f_dur = max(0.2, f_e - f_s)
                        f_spd = round(max(SPEED_MIN, min(SPEED_MAX, f_dur / max(0.2, gap))), 3)
                        f_src = str(fsh.get("source_video") or "")
                        planned_shots.append({
                            "shot_id": fsh["shot_id"],
                            "source_video": f_src,
                            "src_start": f_s,
                            "src_end": f_e,
                            "out_duration": gap,
                            "speed": f_spd,
                            "match_level": "same_group" if fsh in same_group_pool else "fallback_same_src",
                            "zoom": round(self.rng.uniform(z_min, z_max), 3),
                            "mirror": beat_mirror,
                        })
                        used_shot_ids.add(fsh["shot_id"])
                        used_intervals.append((f_src, f_s, f_e))

            # Guarantee forward chronological flow inside every Beat (NEVER jump backwards 51s -> 38s -> 29s!)
            if len(planned_shots) > 1 and len({p["source_video"] for p in planned_shots}) == 1:
                planned_shots.sort(key=lambda p: float(p.get("src_start") or 0.0))

            # Auto-Merge Adjacent Shots tuned per mode:
            # - multi_compilation & non_linear: merge consecutive shots within <= 1.8s gap into ONE smooth continuous block
            # - chronological (movie review): only merge strictly adjacent slices <= 0.35s to preserve crisp movie scene cuts
            cat_mode = str(shot_catalog.get("detected_mode") or "chronological").strip().lower()
            merge_gap_sec = 0.35 if cat_mode == "chronological" else 1.8
            if len(planned_shots) > 1:
                merged_ps: list[dict[str, Any]] = []
                for seg in planned_shots:
                    if (
                        merged_ps
                        and merged_ps[-1]["source_video"] == seg["source_video"]
                        and merged_ps[-1].get("mirror") == seg.get("mirror")
                        and -0.15 <= (float(seg["src_start"]) - float(merged_ps[-1]["src_end"])) <= merge_gap_sec
                    ):
                        prev = merged_ps[-1]
                        new_src_s = float(prev["src_start"])
                        new_src_e = max(float(prev["src_end"]), float(seg["src_end"]))
                        new_src_dur = max(0.2, new_src_e - new_src_s)
                        new_out_dur = round(float(prev["out_duration"]) + float(seg["out_duration"]), 3)
                        ratio = new_src_dur / max(0.2, new_out_dur)
                        if SPEED_MIN <= ratio <= 1.30:
                            prev["src_end"] = round(new_src_e, 3)
                            prev["out_duration"] = new_out_dur
                            prev["speed"] = round(ratio, 3)
                            m_ids = list(prev.get("merged_shot_ids") or [prev["shot_id"]])
                            if seg["shot_id"] not in m_ids:
                                m_ids.append(seg["shot_id"])
                            prev["merged_shot_ids"] = m_ids
                            continue
                    merged_ps.append(seg)
                planned_shots = merged_ps

            # === 5-TIER CONTINUOUS-EXTENSION PRIORITY LADDER ("LIỀN MẠCH TRƯỚC — GHÉP CẢNH SAU") ===
            # Consensus Neon + Sol:
            #   Tier 1: Soft speed-fit [0.80x..1.00x] on current clip(s)
            #   Tier 2: Continuous forward extension (src_end += needed) inside valid room (clamped by EOF / unusable / reserved / used)
            #   Tier 3: Adjacent same-source Donor Rebalance (previous beat slows gently >= 0.80x to donate tail -> zero overlap, zero jump-cut!)
            #   Tier 4: Continuous backward extension (src_start -= needed) into unused valid room + speed down to 0.72x
            #   Tier 5: Last-resort extra same-source shot + controlled speed-fit so sum(out_duration) == need_dur ALWAYS holds (0 freeze!)
            if planned_shots:
                def _rebalance_speed_to_fit(
                    segs: list[dict[str, Any]],
                    target_total: float,
                    min_spd: float = 0.80,
                    max_spd: float = 1.35,
                ) -> bool:
                    total_src = sum(max(0.2, float(p["src_end"]) - float(p["src_start"])) for p in segs)
                    if total_src <= 0.2 or target_total <= 0.2:
                        return False
                    req_spd = total_src / target_total
                    if req_spd < min_spd - 1e-4 or req_spd > max_spd + 1e-4:
                        return False
                    rem = round(target_total, 3)
                    for idx_p, p in enumerate(segs):
                        s_dur = max(0.2, float(p["src_end"]) - float(p["src_start"]))
                        if idx_p == len(segs) - 1:
                            o_dur = max(0.2, round(rem, 3))
                        else:
                            o_dur = max(0.2, round(target_total * (s_dur / total_src), 3))
                            rem = round(rem - o_dur, 3)
                        p["out_duration"] = o_dur
                        p["speed"] = round(max(0.35, min(1.50, s_dur / o_dur)), 3)
                    return True

                def _real_playback_sum(segs: list[dict[str, Any]]) -> float:
                    total = 0.0
                    for p in segs:
                        s_dur = max(0.0, float(p["src_end"]) - float(p["src_start"]))
                        spd = max(0.2, float(p.get("speed") or 1.0))
                        total += min(float(p.get("out_duration") or 0.0), s_dur / spd)
                    return round(total, 3)

                def _total_src_len(segs: list[dict[str, Any]]) -> float:
                    return round(sum(max(0.0, float(p["src_end"]) - float(p["src_start"])) for p in segs), 3)

                cur_out_sum = _real_playback_sum(planned_shots)
                shortfall_sec = round(need_dur - cur_out_sum, 3)

                if shortfall_sec > 0.04 or abs(shortfall_sec) > 0.04:
                    # --- TIER 1: Soft speed-fit [0.80x..1.35x] on existing clip(s) ---
                    fitted = _rebalance_speed_to_fit(planned_shots, need_dur, min_spd=0.80, max_spd=1.35)

                    # --- TIER 2: Continuous Forward Extension (src_end -> src_end + needed) ---
                    if not fitted and shortfall_sec > 0.04:
                        last_seg = planned_shots[-1]
                        l_src = str(last_seg.get("source_video") or "")
                        l_end = float(last_seg["src_end"])
                        eof_ceil = source_max_end_by_src.get(l_src, l_end)
                        # Clamp against unusable intervals, reserved future shots, and already-used intervals strictly after l_end
                        blockers_after: list[float] = [eof_ceil]
                        for u_s, _u_e in unusable_intervals_by_src.get(l_src, []):
                            if u_s >= l_end - 0.05:
                                blockers_after.append(max(l_end, u_s - 0.04))
                        for r_sid in reserved_later:
                            r_sh = shot_map.get(r_sid)
                            if r_sh and str(r_sh.get("source_video") or "") == l_src:
                                r_s = float(r_sh.get("start") or 0.0)
                                if r_s >= l_end - 0.05:
                                    blockers_after.append(max(l_end, r_s - 0.04))
                        for u_src, u_s, _u_e in used_intervals:
                            if u_src == l_src and u_s >= l_end + 0.05:
                                blockers_after.append(max(l_end, u_s - 0.04))
                        max_fwd_end = round(min(blockers_after), 3)
                        avail_fwd = round(max(0.0, max_fwd_end - l_end), 3)
                        want_1x = round(max(0.0, need_dur - _total_src_len(planned_shots)), 3)
                        if avail_fwd >= 0.08 and want_1x > 0.0:
                            add_fwd = round(min(avail_fwd, want_1x), 3)
                            new_l_end = round(l_end + add_fwd, 3)
                            last_seg["src_end"] = new_l_end
                            used_intervals.append((l_src, l_end, new_l_end))
                            for _sh in same_src_shots:
                                if float(_sh["start"]) < new_l_end - 0.2 and float(_sh["end"]) > l_end + 0.2:
                                    used_shot_ids.add(_sh["shot_id"])
                            if not is_flash_forward_hook:
                                _ext_key = (infer_source_id(str(last_seg.get("shot_id") or ""), fallback="V1"), make_source_hash(l_src))
                                if new_l_end > last_body_end_by_src.get(_ext_key, 0.0):
                                    last_body_end_by_src[_ext_key] = new_l_end
                            fitted = _rebalance_speed_to_fit(planned_shots, need_dur, min_spd=0.80, max_spd=1.35)

                    # --- TIER 3A: Continuous Backward Extension into Unused Valid Room (src_start -= needed) ---
                    # Absorbing any unused gap immediately before src_start first also ensures first_seg touches
                    # prev_beat's tail cleanly for Donor Rebalance below!
                    if not fitted and shortfall_sec > 0.04:
                        first_seg = planned_shots[0]
                        f_src = str(first_seg.get("source_video") or "")
                        f_start = float(first_seg["src_start"])
                        blockers_before: list[float] = [0.04]
                        for _u_s, u_e in unusable_intervals_by_src.get(f_src, []):
                            if u_e <= f_start + 0.05:
                                blockers_before.append(min(f_start, u_e + 0.04))
                        for u_src, _u_s, u_e in used_intervals:
                            if u_src == f_src and u_e <= f_start - 0.05:
                                blockers_before.append(min(f_start, u_e + 0.04))
                        min_bwd_start = round(max(blockers_before), 3)
                        avail_bwd = round(max(0.0, f_start - min_bwd_start), 3)
                        want_080 = round(max(0.0, need_dur * 0.80 - _total_src_len(planned_shots)), 3)
                        if avail_bwd >= 0.05 and want_080 > 0.0:
                            add_bwd = round(min(avail_bwd, want_080), 3)
                            new_f_start = round(f_start - add_bwd, 3)
                            first_seg["src_start"] = new_f_start
                            used_intervals.append((f_src, new_f_start, f_start))
                            fitted = _rebalance_speed_to_fit(planned_shots, need_dur, min_spd=0.72, max_spd=1.35)

                    # --- TIER 3B: Adjacent Same-Source Donor Rebalance (previous beat slows >= 0.80x to donate tail) ---
                    if not fitted and shortfall_sec > 0.04 and planned_beats:
                        prev_beat = planned_beats[-1]
                        prev_shots = prev_beat.get("planned_shots") or []
                        prev_role = str(prev_beat.get("role") or "").strip().lower()
                        prev_is_hook = (prev_role == "hook" and int(prev_beat.get("beat_index") or 0) <= 2)
                        if prev_shots and not prev_is_hook:
                            donor_seg = prev_shots[-1]
                            first_seg = planned_shots[0]
                            d_src = str(donor_seg.get("source_video") or "")
                            f_src = str(first_seg.get("source_video") or "")
                            d_end = float(donor_seg["src_end"])
                            f_start = float(first_seg["src_start"])
                            if d_src == f_src and abs(f_start - d_end) <= 0.35:
                                d_out = float(donor_seg.get("out_duration") or 0.0)
                                d_src_cur = max(0.0, d_end - float(donor_seg["src_start"]))
                                d_src_min = max(0.90, round(d_out * 0.80, 3))
                                max_donate = round(max(0.0, d_src_cur - d_src_min), 3)
                                need_for_080 = round(max(0.0, need_dur * 0.80 - _total_src_len(planned_shots)), 3)
                                donate = round(min(max_donate, need_for_080), 3)
                                if donate >= 0.25 and d_out > 0.2:
                                    new_boundary = round(d_end - donate, 3)
                                    donor_seg["src_end"] = new_boundary
                                    donor_seg["speed"] = round(max(0.80, min(1.35, (new_boundary - float(donor_seg["src_start"])) / d_out)), 3)
                                    first_seg["src_start"] = new_boundary
                                    fitted = _rebalance_speed_to_fit(planned_shots, need_dur, min_spd=0.72, max_spd=1.35)

                    # --- TIER 5: Last-Resort Extra Same-Source Shot + Controlled Speed-Fit ---
                    if not fitted:
                        fitted = _rebalance_speed_to_fit(planned_shots, need_dur, min_spd=0.68, max_spd=1.35)
                    if not fitted:
                        in_beat_ids = {str(p.get("shot_id") or "") for p in planned_shots}
                        extra_tiers = [
                            [s for s in same_group_pool if s["shot_id"] not in used_shot_ids and s["shot_id"] not in in_beat_ids],
                            [s for s in same_src_shots if s["shot_id"] not in used_shot_ids and s["shot_id"] not in in_beat_ids],
                            [s for s in same_src_shots if s["shot_id"] not in in_beat_ids],
                            list(same_src_shots),
                        ]
                        guard_iters = 0
                        while not fitted and guard_iters < 3:
                            guard_iters += 1
                            picked_extra = None
                            anchor_end = max(float(p["src_end"]) for p in planned_shots)
                            for tier_pool in extra_tiers:
                                cands = [s for s in tier_pool if (float(s["end"]) - float(s["start"])) >= 0.8]
                                if cands:
                                    picked_extra = min(
                                        cands,
                                        key=lambda s: (
                                            0 if s["shot_id"] not in in_beat_ids else 1,
                                            0 if float(s["start"]) >= anchor_end - 0.1 else 1,
                                            -(float(s["end"]) - float(s["start"])),
                                        ),
                                    )
                                    break
                            if picked_extra is None:
                                break
                            ex_s = round(float(picked_extra["start"]) + 0.04, 3)
                            ex_e = round(max(ex_s + 0.3, float(picked_extra["end"]) - 0.04), 3)
                            ex_full = max(0.2, ex_e - ex_s)
                            rem_need = max(0.8, round(need_dur - _total_src_len(planned_shots), 3))
                            take_dur = min(ex_full, rem_need)
                            planned_shots.append({
                                "shot_id": picked_extra["shot_id"],
                                "source_video": str(picked_extra.get("source_video") or ""),
                                "src_start": ex_s,
                                "src_end": round(ex_s + take_dur, 3),
                                "out_duration": round(take_dur, 3),
                                "speed": 1.0,
                                "match_level": "fallback_same_src",
                                "zoom": round(self.rng.uniform(z_min, z_max), 3),
                                "mirror": beat_mirror,
                            })
                            in_beat_ids.add(str(picked_extra["shot_id"]))
                            used_shot_ids.add(str(picked_extra["shot_id"]))
                            fitted = _rebalance_speed_to_fit(planned_shots, need_dur, min_spd=0.65, max_spd=1.35)

                    if not fitted:
                        # Absolute worst-case emergency floor (e.g., 1s clip for 10s voice) — STILL never freeze!
                        total_src = max(0.2, _total_src_len(planned_shots))
                        rem = round(need_dur, 3)
                        for idx_p, p in enumerate(planned_shots):
                            s_dur = max(0.2, float(p["src_end"]) - float(p["src_start"]))
                            o_dur = max(0.2, round(rem, 3)) if idx_p == len(planned_shots) - 1 else max(0.2, round(need_dur * (s_dur / total_src), 3))
                            rem = round(rem - o_dur, 3)
                            p["out_duration"] = o_dur
                            p["speed"] = round(max(0.35, min(1.50, s_dur / o_dur)), 3)

            entry = dict(beat)
            entry["planned_shots"] = planned_shots
            planned_beats.append(entry)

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

    def _render_single_shot(self, source_video: str, shot: dict[str, Any], out_mp4: Path) -> None:
        eff_src = str(shot.get("source_video") or "") or source_video
        src_s = float(shot["src_start"])
        src_e = float(shot["src_end"])
        src_dur = max(0.2, src_e - src_s)
        vf = self._build_canvas_filter(
            zoom=float(shot.get("zoom", 1.04)),
            mirror=bool(shot.get("mirror", False)),
            speed=float(shot.get("speed", 1.0)),
            out_dur=float(shot["out_duration"]),
        )
        uses_complex = ";" in vf
        cmd = ["ffmpeg", "-y", "-ss", f"{src_s:.3f}", "-t", f"{src_dur:.3f}", "-i", eff_src]
        if uses_complex:
            cmd += ["-filter_complex", f"[0:v]{vf}[vout]", "-map", "[vout]"]
        else:
            cmd += ["-vf", vf]
        cmd += ["-an"] + self._encoder_args() + [str(out_mp4)]
        try:
            _run_ffmpeg(cmd, label="render_shot")
        except Exception:
            # Fallback to CPU libx264 if GPU encoder fails mid-run
            cmd_cpu = ["ffmpeg", "-y", "-ss", f"{src_s:.3f}", "-t", f"{src_dur:.3f}", "-i", eff_src]
            if uses_complex:
                cmd_cpu += ["-filter_complex", f"[0:v]{vf}[vout]", "-map", "[vout]"]
            else:
                cmd_cpu += ["-vf", vf]
            cmd_cpu += ["-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", str(out_mp4)]
            _run_ffmpeg(cmd_cpu, label="render_shot_cpu")

    def _render_original_insert(self, source_video: str, start: float, end: float, out_mp4: Path) -> None:
        dur = max(0.5, end - start)
        vf = self._build_canvas_filter(zoom=1.02, mirror=False, speed=1.0, out_dur=dur)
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
        frame_transform: dict[str, Any] | None = None,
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

        concat_entries: list[Path] = []
        segment_manifest: list[dict[str, Any]] = []
        hook_offset_sec = 0.0

        # Optional Cold Open Original Hook at 00:00
        if isinstance(cold_open_hook, dict) and cold_open_hook.get("enabled"):
            h_s = float(cold_open_hook.get("start") or 0.0)
            h_e = float(cold_open_hook.get("end") or 0.0)
            h_src = str(cold_open_hook.get("source_video") or "") or source_video
            if h_e - h_s >= 1.5:
                hook_mp4 = seg_dir / "000_cold_open_hook.mp4"
                self._render_original_insert(h_src, h_s, h_e, hook_mp4)
                h_dur = probe_audio_duration(hook_mp4) or (h_e - h_s)
                concat_entries.append(hook_mp4)
                segment_manifest.append({
                    "kind": "hook",
                    "video_path": str(hook_mp4),
                    "audio_path": "",
                    "has_embedded_audio": True,
                    "duration_sec": round(h_dur, 3),
                })
                hook_offset_sec = round(h_dur, 3)

        # Shift beat timeline timestamps if Cold Open Hook was prepended
        if hook_offset_sec > 0.0:
            for b in planned:
                b["timeline_start"] = round(float(b.get("timeline_start", 0.0)) + hook_offset_sec, 3)
                b["timeline_end"] = round(float(b.get("timeline_end", 0.0)) + hook_offset_sec, 3)

        for beat in planned:
            b_idx = int(beat.get("beat_index", 0))
            shots = beat.get("planned_shots") or []
            if not shots:
                continue

            shot_files: list[Path] = []
            for s_idx, sh in enumerate(shots, start=1):
                sp = seg_dir / f"b{b_idx:03d}_s{s_idx:02d}.mp4"
                self._render_single_shot(source_video, sh, sp)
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

            # Mux Beat visual with Beat's exact voice audio (+ optional ambient original audio bed)
            beat_mux = seg_dir / f"beat_{b_idx:03d}_mux.mp4"
            if ambient_bed and shots:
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
            concat_entries.append(beat_mux)
            segment_manifest.append({
                "kind": "beat",
                "beat_index": b_idx,
                "video_path": str(beat_vid),
                "audio_path": str(beat["audio_path"]),
                "has_embedded_audio": False,
                "duration_sec": float(beat["audio_duration_sec"]),
            })

            ins = beat.get("original_insert") or {}
            if ins.get("enabled") and float(ins.get("end", 0)) > float(ins.get("start", 0)):
                ins_mp4 = seg_dir / f"beat_{b_idx:03d}_insert.mp4"
                ins_src = str(ins.get("source_video") or "") or source_video
                self._render_original_insert(ins_src, float(ins["start"]), float(ins["end"]), ins_mp4)
                i_dur = probe_audio_duration(ins_mp4) or (float(ins["end"]) - float(ins["start"]))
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
        if bgm_enabled and total_dur > 2.0:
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
        # Running audio in its own pass avoids FFmpeg filtergraph muxing-queue truncation when video & loudnorm+atempo share 1 graph!
        master_audio_m4a = job_path / "master_audio_post.m4a"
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
        out_w = int(ft["canvas_w"]) if has_custom_frame else int(self.width)
        out_h = int(ft["canvas_h"]) if has_custom_frame else int(self.height)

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
                ["ffmpeg", "-hide_banner", "-i", str(out_mp4_path), "-vn", "-af", "volumedetect", "-f", "null", "-"],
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
            "output_mp4": str(out_mp4_path),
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
