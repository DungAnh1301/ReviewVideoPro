"""Atomic Shot Indexer — Shot-First Foundation (0 tokens, local PySceneDetect + OpenCV).

Splits source video into true frame-accurate Atomic Shots (S001, S002, ...),
filters black/static/micro-flicker shots, attaches matching SRT cues to each shot,
detects whether the video is `chronological` (has speech) or `non_linear` (visual-only / silent),
and generates high-clarity 5x5 contact sheets labeled `[S014 | 01:48 | 4.6s]`.
"""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.config_manager import atomic_write_json
from review_engine.story_comprehension_engine import parse_srt_cues

logger = logging.getLogger("ShotIndexer")


def _fmt_mmss(sec: float) -> str:
    s = max(0, int(round(sec)))
    return f"{s // 60:02d}:{s % 60:02d}"


def _detect_raw_atomic_shots(
    video_path: str,
    duration_sec: float,
    multi_source_mode: bool = False,
) -> list[tuple[float, float]]:
    """Run PySceneDetect AdaptiveDetector to extract exact raw shot cuts (NO 10s clustering)."""
    try:
        from scenedetect import SceneManager, open_video
        from scenedetect.detectors import AdaptiveDetector

        video = open_video(video_path)
        sm = SceneManager()
        sm.add_detector(AdaptiveDetector(adaptive_threshold=2.4, min_scene_len=12))
        sm.detect_scenes(video, show_progress=False)
        scene_list = sm.get_scene_list()

        # Shot subdivision tuned for single-video vs multi-link compilation:
        # - Multi-link Shorts/clips: split > 6.5s into ~4.5s smooth shots (~7-11 shots/Short -> 10 Shorts pack into just 3-4 full 5x5 sheets!)
        # - Single Short (<= 120s): split > 4.8s into ~3.2s sub-shots
        # - Regular long video (> 120s): split > 8.0s into ~5.0s sub-shots
        if multi_source_mode:
            max_shot_len = 6.5 if duration_sec <= 120.0 else 9.0
            target_sub_len = 4.5 if duration_sec <= 120.0 else 6.0
        else:
            max_shot_len = 4.8 if duration_sec <= 120.0 else 8.0
            target_sub_len = 3.2 if duration_sec <= 120.0 else 5.0

        shots: list[tuple[float, float]] = []
        for s_tc, e_tc in scene_list:
            s = float(s_tc.get_seconds())
            e = float(min(duration_sec, e_tc.get_seconds()))
            dur = e - s
            if dur <= 0:
                continue
            if dur > max_shot_len:
                n_sub = max(2, int(round(dur / target_sub_len)))
                step = dur / n_sub
                for k in range(n_sub):
                    sub_s = round(s + k * step, 3)
                    sub_e = round(min(e, s + (k + 1) * step), 3)
                    if sub_e - sub_s >= 1.2:
                        shots.append((sub_s, sub_e))
            else:
                shots.append((round(s, 3), round(e, 3)))
        if len(shots) >= 4:
            return shots
    except Exception as exc:
        logger.warning("PySceneDetect AdaptiveDetector lỗi (%s), dùng phân đoạn dự phòng.", exc)

    # Fallback uniform 5s shots
    out: list[tuple[float, float]] = []
    t = 0.0
    while t < duration_sec:
        nxt = min(duration_sec, t + 5.0)
        if nxt - t >= 1.0:
            out.append((round(t, 3), round(nxt, 3)))
        t = nxt
    return out


def _compose_multi_keyframe_tile(
    frames: list[np.ndarray],
    dur: float,
    motion: float,
    tile_w: int = 384,
    tile_h: int = 216,
) -> np.ndarray:
    """Compose 1, 2 (start|end), or 3 (start|mid|end) keyframes into one crisp cell (0% extra tokens!)."""
    if len(frames) >= 3 and (dur >= 3.8 or (motion >= 8.0 and dur >= 2.2)):
        chosen = [frames[0], frames[1], frames[2]]
    elif len(frames) >= 2 and dur >= 2.0:
        chosen = [frames[0], frames[-1]]
    else:
        mid = frames[len(frames) // 2]
        return cv2.resize(mid, (tile_w, tile_h), interpolation=cv2.INTER_AREA)

    n = len(chosen)
    div_w = 2
    panel_w = (tile_w - div_w * (n - 1)) // n
    canvas = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
    x = 0
    for idx, frm in enumerate(chosen):
        pw = panel_w if idx < n - 1 else (tile_w - x)
        # Center-crop horizontally to preserve aspect ratio nicely inside narrow filmstrip panel
        fh, fw = frm.shape[:2]
        target_ar = pw / max(1.0, float(tile_h))
        src_ar = fw / max(1.0, float(fh))
        if src_ar > target_ar * 1.15:
            crop_w = max(16, int(round(fh * target_ar * 1.15)))
            cx = (fw - crop_w) // 2
            sub = frm[:, cx : cx + crop_w]
        else:
            sub = frm
        resized = cv2.resize(sub, (pw, tile_h), interpolation=cv2.INTER_AREA)
        canvas[:, x : x + pw] = resized
        x += pw
        if idx < n - 1:
            canvas[:, x : x + div_w] = (40, 220, 255)  # crisp yellow divider in BGR
            x += div_w
    return canvas


def _score_and_grab_shot_frame(
    cap: cv2.VideoCapture, start: float, end: float
) -> tuple[np.ndarray | None, float, float]:
    """Grab 1–3 keyframes (start/mid/end filmstrip for longer or high-motion shots) + luma & motion."""
    dur = max(0.1, end - start)
    t_a = start + dur * 0.2
    t_m = start + dur * 0.5
    t_b = start + dur * 0.8

    frames: list[np.ndarray] = []
    mid_frame: np.ndarray | None = None
    for idx, t in enumerate((t_a, t_m, t_b)):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frm = cap.read()
        if ok and frm is not None and frm.size > 0:
            frames.append(frm)
            if idx == 1:
                mid_frame = frm

    if not frames:
        return None, 0.0, 0.0
    if mid_frame is None:
        mid_frame = frames[len(frames) // 2]

    gray_mid = cv2.cvtColor(mid_frame, cv2.COLOR_BGR2GRAY)
    mean_luma = float(np.mean(gray_mid))

    motion = 0.0
    if len(frames) >= 2:
        g0 = cv2.resize(cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY), (160, 90))
        g1 = cv2.resize(cv2.cvtColor(frames[-1], cv2.COLOR_BGR2GRAY), (160, 90))
        motion = float(np.mean(cv2.absdiff(g0, g1)))

    tile = _compose_multi_keyframe_tile(frames, dur=dur, motion=motion)
    return tile, round(mean_luma, 1), round(motion, 2)


def _render_5x5_contact_sheets(
    shot_thumbs: list[tuple[dict[str, Any], np.ndarray]],
    out_dir: Path,
    grid_cols: int = 5,
    grid_rows: int = 5,
    cell_w: int = 384,
    cell_h: int = 216,
) -> list[str]:
    """Render high-clarity 5x5 contact sheets (1920x1080) with bold [S014 | 01:48 | 4.6s] labels."""
    out_dir.mkdir(parents=True, exist_ok=True)
    per_sheet = grid_cols * grid_rows
    sheet_paths: list[str] = []

    try:
        font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 20)
    except Exception:
        font = ImageFont.load_default()

    total_sheets = max(1, math.ceil(len(shot_thumbs) / per_sheet))
    for s_idx in range(total_sheets):
        chunk = shot_thumbs[s_idx * per_sheet : (s_idx + 1) * per_sheet]
        canvas = Image.new("RGB", (grid_cols * cell_w, grid_rows * cell_h), (12, 12, 14))
        draw = ImageDraw.Draw(canvas)

        for i, (shot, bgr) in enumerate(chunk):
            r = i // grid_cols
            c = i % grid_cols
            x0, y0 = c * cell_w, r * cell_h

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            im = Image.fromarray(rgb).resize((cell_w, cell_h), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, y0))

            label = f"{shot['shot_id']} | {_fmt_mmss(shot['start'])} | {shot['duration']:.1f}s"
            draw.rectangle([x0, y0, x0 + cell_w, y0 + 28], fill=(0, 0, 0))
            draw.text((x0 + 8, y0 + 3), label, fill=(255, 235, 60), font=font)
            draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + cell_h - 1], outline=(50, 50, 58), width=1)

        sp = out_dir / f"shot_sheet_{s_idx + 1:02d}.jpg"
        canvas.save(sp, "JPEG", quality=88)
        sheet_paths.append(str(sp))

    return sheet_paths


class ShotIndexer:
    """Builds the Atomic Shot Catalog (shot_catalog.json) + 5x5 labeled shot sheets."""

    @classmethod
    def build_catalog(
        cls,
        proxy_video_path: str,
        duration_sec: float,
        job_dir: str | Path,
        srt_path: str | Path = "",
        max_sheet_shots: int = 200,
        multi_source_mode: bool = False,
        skip_sheets: bool = False,
        max_quality_ai: bool = False,
        force: bool = False,
    ) -> dict[str, Any]:
        job_path = Path(job_dir)
        suffix = "_hq" if (max_quality_ai and not skip_sheets) else ""
        catalog_path = job_path / (f"shot_catalog_multi{suffix}.json" if multi_source_mode else f"shot_catalog{suffix}.json")
        sheets_dir = job_path / ("shot_sheets_hq" if max_quality_ai else "shot_sheets")

        if catalog_path.is_file() and not force:
            try:
                cached = json.loads(catalog_path.read_text(encoding="utf-8"))
                sheets_ok = skip_sheets or (
                    cached.get("sheet_paths") and all(os.path.isfile(p) for p in cached["sheet_paths"])
                )
                if (
                    cached.get("schema_version", 1) >= 5
                    and cached.get("shots")
                    and sheets_ok
                ):
                    logger.info("♻️ Tái sử dụng %s (%d Atomic Shots).", catalog_path.name, len(cached["shots"]))
                    return cached
            except Exception:
                pass

        logger.info("🔍 [ShotIndexer] Đang tách 100% cảnh thô nguyên tử (Atomic Shots) từ proxy 360p...")
        raw_shots = _detect_raw_atomic_shots(
            proxy_video_path,
            duration_sec,
            multi_source_mode=multi_source_mode,
        )
        cues = parse_srt_cues(srt_path) if srt_path else []

        # Compute REALISTIC speech coverage (immune to Whisper stretching 1 cue across minutes of silence/music!)
        total_words = sum(len((c.get("text") or "").split()) for c in cues)
        avg_words_per_cue = round(total_words / max(1, len(cues)), 2) if cues else 0.0
        words_per_min = round(total_words / max(0.5, duration_sec / 60.0), 1)
        speech_sec = sum(
            min(max(0.0, c["end"] - c["start"]), max(0.8, len((c.get("text") or "").split()) * 0.55))
            for c in cues
        )
        speech_ratio = round(min(1.0, speech_sec / max(1.0, duration_sec)), 3)
        # Layer 1 (Quantitative): Videos with sparse/no speech OR fragmented filler exclamations (<3.5 words/cue like "Perfetto!", "Wow!") -> non_linear!
        detected_mode = (
            "non_linear"
            if (len(cues) < 6 or words_per_min < 30.0 or speech_ratio < 0.15 or avg_words_per_cue < 3.5)
            else "chronological"
        )

        cap = cv2.VideoCapture(proxy_video_path)
        shots: list[dict[str, Any]] = []
        usable_thumbs: list[tuple[dict[str, Any], np.ndarray]] = []

        try:
            for idx, (s, e) in enumerate(raw_shots, start=1):
                dur = round(e - s, 3)
                frm, luma, motion = _score_and_grab_shot_frame(cap, s, e)
                is_black = luma < 12.0
                is_too_short = dur < 1.2
                is_static = motion < 0.8 and dur > 1.8
                usable = (frm is not None) and (not is_black) and (not is_too_short) and (not is_static)

                srt_txt = " ".join(
                    c["text"] for c in cues if c["end"] >= s + 0.1 and c["start"] <= e - 0.1
                ).strip()

                shot_obj = {
                    "shot_id": f"S{idx:03d}",
                    "start": s,
                    "end": e,
                    "duration": dur,
                    "mean_luma": luma,
                    "motion_score": motion,
                    "usable": usable,
                    "unusable_reason": "black" if is_black else ("too_short" if is_too_short else ("static" if is_static else "")),
                    "srt_text": srt_txt[:320],
                }
                shots.append(shot_obj)
                if usable and frm is not None:
                    usable_thumbs.append((shot_obj, frm))
        finally:
            cap.release()

        if skip_sheets:
            sheet_paths = []
        else:
            # Subsample evenly for contact sheets if a feature-length movie has > max_sheet_shots usable shots
            if len(usable_thumbs) > max_sheet_shots:
                step = len(usable_thumbs) / float(max_sheet_shots)
                sampled = [usable_thumbs[int(i * step)] for i in range(max_sheet_shots)]
            else:
                sampled = usable_thumbs

            if max_quality_ai:
                sheet_paths = _render_5x5_contact_sheets(sampled, sheets_dir, grid_cols=4, grid_rows=4, cell_w=480, cell_h=270)
            else:
                sheet_paths = _render_5x5_contact_sheets(sampled, sheets_dir)

            # Write a compact human/AI-readable text index right inside shot_sheets/ for agy CLI
            timeline_lines = []
            for sh in shots:
                if not sh["usable"]:
                    continue
                txt_part = f" | Thoại: {sh['srt_text']}" if sh["srt_text"] else ""
                timeline_lines.append(
                    f"{sh['shot_id']} [{sh['start']:.1f}s-{sh['end']:.1f}s, {sh['duration']:.1f}s, motion={sh['motion_score']}]{txt_part}"
                )
            (sheets_dir / "shot_timeline.txt").write_text("\n".join(timeline_lines), encoding="utf-8")

        catalog = {
            "schema_version": 5,
            "duration_sec": round(duration_sec, 2),
            "speech_ratio": speech_ratio,
            "words_per_min": words_per_min,
            "detected_mode": detected_mode,
            "total_shots": len(shots),
            "usable_shots": len(usable_thumbs),
            "sheet_paths": sheet_paths,
            "sheets_dir": str(sheets_dir),
            "shots": shots,
        }
        atomic_write_json(catalog_path, catalog)
        logger.info(
            "✅ [ShotIndexer] Đã lập chỉ mục %d Atomic Shots (%d dùng được) -> %d lưới 5×5 | mode=%s (speech=%.0f%%, %.1f từ/phút)",
            len(shots),
            len(usable_thumbs),
            len(sheet_paths),
            detected_mode,
            speech_ratio * 100,
            words_per_min,
        )
        return catalog

    @classmethod
    def build_packed_multi_sheets(
        cls,
        kept_items: list[dict[str, Any]],
        out_dir: str | Path,
        max_total_shots: int = 150,
        max_quality_ai: bool = False,
    ) -> tuple[list[str], int]:
        """Pack ALL usable shots from multiple videos (V1..Vn) into dense 5x5 contact sheets (0 wasted black cells!).

        10 Shorts (~80-100 shots) pack into just 3-4 full 5x5 sheets instead of 10 half-empty sheets,
        allowing Pass 1 Vision to finish in ONE fast CLI call (~60-90s, same speed as a single 30-min video!).
        """
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        for old_f in out_path.glob("shot_sheet_*.jpg"):
            try:
                old_f.unlink()
            except OSError:
                pass

        n_vids = max(1, len(kept_items))
        per_vid_cap = max(6, min(20, max_total_shots // n_vids))

        packed_thumbs: list[tuple[dict[str, Any], np.ndarray]] = []
        timeline_lines: list[str] = []

        for idx, item_pkg in enumerate(kept_items, start=1):
            media = item_pkg["media"]
            cat = item_pkg["catalog"]
            prefix = f"V{idx}_"
            title = str(media.get("title") or f"Video {idx}")[:80]
            dur_s = float(media.get("duration_sec") or 0.0)
            usable_shots = [s for s in (cat.get("shots") or []) if s.get("usable")]
            if not usable_shots:
                continue

            if len(usable_shots) > per_vid_cap:
                step = len(usable_shots) / float(per_vid_cap)
                selected = [usable_shots[int(i * step)] for i in range(per_vid_cap)]
            else:
                selected = usable_shots

            timeline_lines.append(f"=== V{idx}: {title} ({dur_s:.1f}s) ===")
            cap = cv2.VideoCapture(str(media["proxy_video"]))
            try:
                for sh in selected:
                    frm, _luma, _motion = _score_and_grab_shot_frame(cap, sh["start"], sh["end"])
                    if frm is None:
                        continue
                    ns_shot = dict(sh)
                    ns_shot["shot_id"] = f"{prefix}{sh['shot_id']}"
                    packed_thumbs.append((ns_shot, frm))
                    txt_part = f" | Thoại: {sh['srt_text'][:120]}" if sh.get("srt_text") else ""
                    timeline_lines.append(
                        f"  {ns_shot['shot_id']} ({sh['start']:.1f}s-{sh['end']:.1f}s, {sh['duration']:.1f}s){txt_part}"
                    )
            finally:
                cap.release()
            timeline_lines.append("")

        if max_quality_ai:
            sheet_paths = _render_5x5_contact_sheets(packed_thumbs, out_path, grid_cols=4, grid_rows=4, cell_w=480, cell_h=270)
            grid_lbl = "4×4 Full HD"
        else:
            sheet_paths = _render_5x5_contact_sheets(packed_thumbs, out_path)
            grid_lbl = "5×5"
        (out_path / "shot_timeline.txt").write_text("\n".join(timeline_lines), encoding="utf-8")
        logger.info(
            "📦 [Packed Multi-Sheets] Đã nén %d cảnh của %d video vào đúng %d lưới %s kín ô (0 ô thừa)!",
            len(packed_thumbs),
            len(kept_items),
            len(sheet_paths),
            grid_lbl,
        )
        return sheet_paths, len(packed_thumbs)
