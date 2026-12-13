"""CapCut PC Draft Exporter — Bắn dự án dựng sẵn đa track thẳng vào CapCut PC.

Creates a self-contained CapCut PC draft project folder inside `com.lveditor.draft/`
with `draft_content.json`, `draft_meta_info.json`, and local `Resources/` copies so
the user opens CapCut PC and immediately sees:
- Track Video (per-beat Atomic Shot clips OR single assembled MP4)
- Track Audio (Voice narration track separated cleanly from original Hook/Insert clips)
- Track Text (All SRT subtitle cues converted into editable CapCut Text blocks)
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from review_engine.story_comprehension_engine import parse_srt_cues

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def is_capcut_running() -> bool:
    """Read-only check whether CapCut PC (`CapCut.exe`) is currently open on Windows.

    NEVER touches `root_meta_info.json` or modifies any CapCut process.
    """
    if os.name != "nt":
        return False
    try:
        res = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq CapCut.exe", "/NH"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="ignore",
            creationflags=CREATE_NO_WINDOW,
            timeout=3,
        )
        return "capcut.exe" in (res.stdout or "").lower()
    except Exception:
        return False


def _probe_video_stream_duration(video_path: Path) -> float:
    """Measure the EXACT video-stream duration (`v:0`), ignoring longer AAC audio padding that causes 1-2 black end frames."""
    try:
        res = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=CREATE_NO_WINDOW,
        )
        val = (res.stdout or "").strip().splitlines()
        if val:
            d = float(val[0].strip())
            if d > 0.05:
                return d
    except Exception:
        pass
    return 0.0


def _probe_video_display_size(path: Path, fallback_w: int = 1920, fallback_h: int = 1080) -> tuple[int, int]:
    """Probe display `(width, height)` of a video file, accounting for 90/270 rotation & SAR."""
    if not path.is_file():
        return int(fallback_w), int(fallback_h)
    try:
        res = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,sample_aspect_ratio:stream_tags=rotate:stream_side_data=rotation",
                "-of",
                "json",
                str(path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="ignore",
            creationflags=CREATE_NO_WINDOW,
            timeout=8,
        )
        data = json.loads(res.stdout or "{}")
        streams = data.get("streams") or []
        if not streams:
            return int(fallback_w), int(fallback_h)
        st = streams[0]
        w = int(st.get("width") or 0)
        h = int(st.get("height") or 0)
        if w <= 0 or h <= 0:
            return int(fallback_w), int(fallback_h)
        # Account for non-square sample aspect ratio (SAR) if present
        sar = str(st.get("sample_aspect_ratio") or "").strip()
        if ":" in sar:
            num_s, den_s = sar.split(":", 1)
            try:
                num, den = int(num_s), int(den_s)
                if num > 0 and den > 0 and num != den:
                    w = int(round(w * num / den))
            except ValueError:
                pass
        # Account for rotation metadata (tags.rotate or side_data_list[].rotation)
        rot = 0
        tags = st.get("tags") or {}
        if "rotate" in tags:
            try:
                rot = int(round(float(tags["rotate"])))
            except Exception:
                rot = 0
        for sd in st.get("side_data_list") or []:
            if isinstance(sd, dict) and "rotation" in sd:
                try:
                    rot = int(round(float(sd["rotation"])))
                except Exception:
                    pass
        if abs(rot) % 180 == 90:
            w, h = h, w
        return max(2, w), max(2, h)
    except Exception:
        return int(fallback_w), int(fallback_h)


def default_capcut_drafts_dir() -> str:
    return str(Path(os.environ.get("LOCALAPPDATA", "")) / "CapCut" / "User Data" / "Projects" / "com.lveditor.draft")


def _count_capcut_projects(folder: Path) -> int:
    """Count how many CapCut project subfolders (containing draft_content.json) live in `folder`."""
    cnt = 0
    try:
        for child in folder.iterdir():
            if child.is_dir() and (
                (child / "draft_content.json").is_file() or (child / "draft_meta_info.json").is_file()
            ):
                cnt += 1
    except Exception:
        pass
    return cnt


def scan_capcut_draft_folders() -> list[dict[str, Any]]:
    """Scan all drives on Windows PC to locate CapCut / JianyingPro draft project folders."""
    import string

    found: dict[str, dict[str, Any]] = {}

    def _register(p: Path, reason: str = "") -> None:
        try:
            rp = str(p.resolve())
        except Exception:
            rp = str(p)
        key = os.path.normcase(rp)
        if key in found or not p.is_dir():
            return
        proj_cnt = _count_capcut_projects(p)
        has_root_meta = (p / "root_meta_info.json").is_file()
        found[key] = {
            "path": rp,
            "project_count": proj_cnt,
            "has_root_meta": has_root_meta,
            "reason": reason,
        }

    # 1. Check standard CapCut & JianyingPro paths first
    local_app = Path(os.environ.get("LOCALAPPDATA", ""))
    for rel in (
        local_app / "CapCut" / "User Data" / "Projects" / "com.lveditor.draft",
        local_app / "JianyingPro" / "User Data" / "Projects" / "com.lveditor.draft",
    ):
        if rel.is_dir():
            _register(rel, "Mặc định AppData")

    # 2. Check CapCut global settings for custom user-configured draft path
    for cfg_file in (
        local_app / "CapCut" / "User Data" / "Config" / "globalSettings",
        local_app / "CapCut" / "User Data" / "Config" / "settings.json",
    ):
        if cfg_file.is_file():
            try:
                raw_txt = cfg_file.read_text(encoding="utf-8", errors="ignore")
                import re
                for m in re.findall(r"[A-Za-z]:[/\\][^\"'\r\n]+", raw_txt):
                    cand = Path(m.replace("\\\\", "\\"))
                    if cand.is_dir() and ("draft" in cand.name.lower() or "capcut" in str(cand).lower()):
                        _register(cand, "Từ cấu hình CapCut")
            except Exception:
                pass

    # 3. Fast bounded scan across all available drives (skipping heavy system/dev dirs)
    skip_dirs = {
        "windows", "$recycle.bin", "system volume information", "program files",
        "program files (x86)", "programdata", "node_modules", ".git", "__pycache__",
        "venv", ".venv", "temp", "cache", "appdata", "perflogs", "recovery",
    }
    drives = [f"{d}:\\" for d in string.ascii_uppercase if os.path.isdir(f"{d}:\\")]

    for drv in drives:
        base_depth = drv.rstrip("\\").count("\\")
        for root_str, dirs, files in os.walk(drv, topdown=True):
            cur_depth = root_str.rstrip("\\").count("\\") - base_depth
            # Prune system/irrelevant folders & limit depth to 4 for fast PC-wide scan
            dirs[:] = [
                d for d in dirs
                if d.lower() not in skip_dirs and not d.startswith(".")
            ] if cur_depth < 4 else []

            rp = Path(root_str)
            lname = rp.name.lower()
            if lname == "com.lveditor.draft" or "root_meta_info.json" in files:
                _register(rp, f"Quét ổ {drv[:2]}")
                dirs[:] = []
                continue
            if "draft_content.json" in files and rp.parent.is_dir():
                _register(rp.parent, f"Chứa project CapCut ({drv[:2]})")
                dirs[:] = []
                continue

    results = list(found.values())
    results.sort(key=lambda x: (1 if x["has_root_meta"] else 0, x["project_count"]), reverse=True)
    return results


def _us(sec: float) -> int:
    return max(0, int(round(float(sec) * 1_000_000)))


def _uid() -> str:
    return str(uuid.uuid4()).upper()


def _build_word_timings(text: str, duration_ms: int) -> tuple[dict[str, list[Any]], list[dict[str, Any]]]:
    """Generate word-by-word timing tokens (ms) so CapCut recognizes & animates Caption Templates."""
    import re

    clean = " ".join((text or "").replace("\r", " ").replace("\n", " ").split())
    if not clean:
        return {"start_time": [], "end_time": [], "text": []}, []

    tokens = [tok for tok in re.split(r"(\s+)", clean) if tok]
    word_weights = [max(1, len(tok)) if not tok.isspace() else 0 for tok in tokens]
    total_w = max(1, sum(word_weights))
    dur_ms = max(200, int(duration_ms))

    starts: list[int] = []
    ends: list[int] = []
    texts: list[str] = []
    frag_words: list[dict[str, Any]] = []

    cursor = 0
    for tok, w in zip(tokens, word_weights):
        if tok.isspace():
            starts.append(cursor)
            ends.append(cursor)
            texts.append(" ")
            frag_words.append({"start_time": cursor, "end_time": cursor, "text": " "})
        else:
            step = max(40, int(round(dur_ms * (w / total_w))))
            nxt = min(dur_ms, cursor + step)
            starts.append(cursor)
            ends.append(nxt)
            texts.append(tok)
            frag_words.append({"start_time": cursor, "end_time": nxt, "text": tok})
            cursor = nxt
    if ends:
        ends[-1] = dur_ms
        frag_words[-1]["end_time"] = dur_ms

    return {"start_time": starts, "end_time": ends, "text": texts}, frag_words


def _make_caption_material(
    mat_id: str,
    text: str,
    duration_ms: int,
    group_id: str,
    recognize_task_id: str,
    language: str = "en-US",
    precomputed_words: dict[str, list[Any]] | None = None,
    precomputed_frag_words: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Create a genuine CapCut PC Caption (Phụ đề) material so Caption Templates & Apply-to-All work."""
    clean = " ".join((text or "").replace("\r", " ").replace("\n", " ").split())
    if precomputed_words and precomputed_frag_words:
        words_obj, frag_words = precomputed_words, precomputed_frag_words
    else:
        words_obj, frag_words = _build_word_timings(clean, duration_ms)
    content_obj = {
        "text": clean,
        "styles": [
            {
                "fill": {"alpha": 1.0, "content": {"render_type": "solid", "solid": {"alpha": 1.0, "color": [1.0, 1.0, 1.0]}}},
                "font": {"id": "", "path": ""},
                "range": [0, len(clean)],
                "size": 10.0,
                "strokes": [{"content": {"solid": {"alpha": 1.0, "color": [0.0, 0.0, 0.0]}}, "width": 0.08}],
            }
        ],
    }
    mat = {
        "id": mat_id,
        "name": _uid(),
        "type": "subtitle",
        "add_type": 1,
        "group_id": group_id,
        "recognize_task_id": recognize_task_id,
        "recognize_text": clean,
        "recognize_type": 0,
        "recognize_model": "",
        "punc_model": "",
        "language": language,
        "content": json.dumps(content_obj, ensure_ascii=False),
        "base_content": "",
        "words": words_obj,
        "current_words": {"start_time": [], "end_time": [], "text": []},
        "caption_template_info": {
            "resource_id": "",
            "third_resource_id": "",
            "resource_name": "",
            "category_id": "",
            "category_name": "",
            "effect_id": "",
            "request_id": "",
            "path": "",
            "is_new": False,
            "source_platform": 0,
        },
        "combo_info": {"text_templates": []},
        "font_size": 10.0,
        "text_size": 30,
        "alignment": 1,
        "line_feed": 1,
        "line_max_width": 0.82,
        "force_apply_line_max_width": True,
        "check_flag": 7,
        "global_alpha": 1.0,
        "text_color": "#ffffffff",
        "text_alpha": 1.0,
        "use_effect_default_color": True,
        "is_rich_text": False,
        "sub_type": 0,
        "sub_template_id": -1,
        "multi_language_current": "none",
        "translate_original_text": "",
    }
    return mat, frag_words


def _synthesize_hook_whoosh_wav(dst_path: Path, duration_sec: float = 0.36, sample_rate: int = 44100) -> Path:
    """Synthesize a clean, soft cinematic Whoosh transition SFX WAV offline (0 external assets)."""
    import math
    import random
    import struct
    import wave

    n_samples = max(1000, int(round(duration_sec * sample_rate)))
    rng = random.Random(42)
    lp_state = 0.0
    frames = bytearray()
    for i in range(n_samples):
        t = i / float(n_samples)
        # Bell envelope peaking right at the cut seam (t = 0.5)
        env = math.sin(math.pi * t) ** 1.7
        # Sweeping low-pass filtered air noise + subtle sub-bass thump
        cutoff = 0.04 + 0.24 * math.sin(math.pi * t)
        white = rng.uniform(-1.0, 1.0)
        lp_state += cutoff * (white - lp_state)
        sub = 0.28 * math.sin(2.0 * math.pi * (95.0 + 70.0 * t) * (i / float(sample_rate)))
        sample = max(-0.95, min(0.95, (lp_state * 0.85 + sub) * env * 0.72))
        val = int(sample * 32767.0)
        frames.extend(struct.pack("<hh", val, val))

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dst_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))
    return dst_path


def _write_flash_overlay_png(dst_path: Path, width: int = 16, height: int = 16) -> Path:
    """Write a tiny valid pure-white PNG for a clean 0.16s offline CapCut Flash transition overlay."""
    import struct
    import zlib

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw_rows = b"".join(b"\x00" + (b"\xff\xff\xff" * width) for _ in range(height))
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows, 9))
        + _chunk(b"IEND", b"")
    )
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_bytes(png_bytes)
    return dst_path


def _make_part_marker_material(mat_id: str, text: str) -> dict[str, Any]:
    """Create a plain CapCut PC Text material (`type='text'`) for Part 1/2/3 cut-point guidance."""
    clean = " ".join((text or "").replace("\r", " ").replace("\n", " ").split())
    content_obj = {
        "text": clean,
        "styles": [
            {
                "fill": {"alpha": 1.0, "content": {"render_type": "solid", "solid": {"alpha": 1.0, "color": [1.0, 0.84, 0.31]}}},
                "font": {"id": "", "path": ""},
                "range": [0, len(clean)],
                "size": 9.0,
                "bold": True,
                "strokes": [{"content": {"solid": {"alpha": 1.0, "color": [0.0, 0.0, 0.0]}}, "width": 0.10}],
            }
        ],
    }
    return {
        "id": mat_id,
        "name": clean[:42] or "PART",
        "type": "text",
        "add_type": 0,
        "content": json.dumps(content_obj, ensure_ascii=False),
        "base_content": "",
        "line_max_width": 0.88,
        "force_apply_line_max_width": True,
        "check_flag": 7,
        "global_alpha": 1.0,
        "text_color": "#ffffd54f",
        "text_alpha": 1.0,
        "use_effect_default_color": True,
        "is_rich_text": False,
        "sub_type": 0,
        "sub_template_id": -1,
        "multi_language_current": "none",
        "translate_original_text": "",
    }


def export_to_capcut_draft(
    project_name: str,
    drafts_root: str | Path,
    canvas_width: int = 1920,
    canvas_height: int = 1080,
    fps: int = 30,
    mode: str = "multi_track",  # multi_track | single_video
    single_video_path: str | Path = "",
    segment_manifest: list[dict[str, Any]] | None = None,
    srt_path: str | Path = "",
    word_cues: list[dict[str, Any]] | None = None,
    language: str = "en-US",
    playback_speed: float = 1.0,
    audio_volume: float = 1.0,
    frame_transform: dict[str, Any] | None = None,
    part_markers: list[dict[str, Any]] | None = None,
) -> Path:
    """Create a complete CapCut PC draft directory ready to open and edit in CapCut."""
    from studios.frame_studio import normalize_frame_transform

    ft = normalize_frame_transform(frame_transform)
    if frame_transform:
        canvas_width = int(ft["canvas_w"])
        canvas_height = int(ft["canvas_h"])
    canvas_ratio = ft["ratio"] if (frame_transform and ft["ratio"] != "custom") else "original"
    clip_obj = {
        "scale": {"x": round(ft["scale_x"] / 100.0, 5), "y": round(ft["scale_y"] / 100.0, 5)},
        "rotation": float(ft["rotation"]),
        "transform": {
            "x": round(ft["pos_x"] / max(1.0, float(canvas_width)), 5),
            "y": round(ft["pos_y"] / max(1.0, float(canvas_height)), 5),
        },
        "flip": {"horizontal": bool(ft["flip_h"]), "vertical": bool(ft["flip_v"])},
        "alpha": 1.0,
    }
    uniform_scale_obj = {"on": bool(ft["uniform_scale"]), "value": 1.0}

    root = Path(drafts_root or default_capcut_drafts_dir())
    root.mkdir(parents=True, exist_ok=True)

    from review_engine.title_hook_ai import format_windows_video_title

    safe_name = format_windows_video_title(project_name or "ReviewVideo", max_chars=82)
    draft_dir = root / safe_name
    if draft_dir.exists():
        n_dup = 2
        while (root / f"{safe_name} ({n_dup})").exists():
            n_dup += 1
        draft_dir = root / f"{safe_name} ({n_dup})"
    res_dir = draft_dir / "Resources"
    res_dir.mkdir(parents=True, exist_ok=True)

    videos_mat: list[dict[str, Any]] = []
    audios_mat: list[dict[str, Any]] = []
    texts_mat: list[dict[str, Any]] = []
    speeds_mat: list[dict[str, Any]] = []
    material_animations: list[dict[str, Any]] = []

    video_segments: list[dict[str, Any]] = []
    voice_segments: list[dict[str, Any]] = []
    text_segments: list[dict[str, Any]] = []
    subtitle_fragments: list[dict[str, Any]] = []

    eff_speed = max(0.5, min(2.0, float(playback_speed or 1.0)))
    # CapCut PC audio volume: 1.0 = 0 dB, 2.0 = +6 dB, 4.0 = +12 dB, 10.0 = +20 dB (CapCut max slider!)
    eff_vol = max(0.1, min(10.0, float(audio_volume if audio_volume is not None else 1.0)))
    eff_fps = max(1, int(round(float(fps or 30))))
    frame_cursor = 0
    cursor_us = 0
    manifest_idx_to_vid_idx: dict[int, int] = {}
    manifest_time_map: list[tuple[float, float, int, int]] = []
    nominal_cursor_sec = 0.0

    if mode == "multi_track" and segment_manifest:
        from core.voice_engine import probe_audio_duration

        for idx, seg in enumerate(segment_manifest, start=1):
            src_dur_us = _us(seg.get("duration_sec", 0.0))
            if src_dur_us <= 0:
                continue
            v_src = Path(str(seg.get("video_path") or ""))
            if not v_src.is_file():
                continue
            v_dst = res_dir / f"clip_{idx:03d}_{seg.get('kind', 'seg')}{v_src.suffix}"
            shutil.copy2(v_src, v_dst)

            # Anti-Black-Frame Shield for CapCut PC:
            # 1) Probe EXACT video-stream duration (`v:0`), NEVER container/AAC duration (which is 20-30ms longer
            #    than the actual video frames and caused 1-2 black frames at EVERY single cut!).
            # 2) Trim 16ms (half a 30fps frame) off the tail of `source_timerange` so CapCut NEVER decodes past the last real video frame.
            # 3) Lock every segment to exact integer `eff_fps` frames (`k * 1_000_000 / fps`) so Compound Clip Part cuts have 0 sub-frame gaps!
            vid_stream_sec = _probe_video_stream_duration(v_dst)
            if vid_stream_sec > 0.1:
                real_vid_dur_us = _us(vid_stream_sec)
                safe_vid_src_us = max(40_000, min(src_dur_us, real_vid_dur_us - 16_000))
            else:
                probed_vid_sec = probe_audio_duration(v_dst)
                real_vid_dur_us = _us(probed_vid_sec) if (probed_vid_sec and probed_vid_sec > 0.1) else src_dur_us
                safe_vid_src_us = max(40_000, min(src_dur_us, real_vid_dur_us))

            seg_eff_speed = max(0.5, min(2.0, float(seg.get("playback_speed") or eff_speed)))
            n_frames = max(2, int(round((safe_vid_src_us / seg_eff_speed) * eff_fps / 1_000_000.0)))
            start_us = int(round(frame_cursor * 1_000_000.0 / eff_fps))
            end_us = int(round((frame_cursor + n_frames) * 1_000_000.0 / eff_fps))
            tgt_dur_us = max(33_333, end_us - start_us)
            cursor_us = start_us

            manifest_idx_to_vid_idx[idx - 1] = len(video_segments)
            nom_d = float(seg.get("duration_sec") or 0.0) / seg_eff_speed
            manifest_time_map.append((nominal_cursor_sec, nominal_cursor_sec + nom_d, start_us, end_us))
            nominal_cursor_sec += nom_d

            vid_src_range_us = safe_vid_src_us
            vid_speed = round(max(0.25, min(2.0, vid_src_range_us / max(33_333, tgt_dur_us))), 6)

            vid_w, vid_h = _probe_video_display_size(v_dst, fallback_w=canvas_width, fallback_h=canvas_height)
            v_mat_id = _uid()
            videos_mat.append({
                "id": v_mat_id,
                "type": "video",
                "path": str(v_dst.resolve()),
                "material_name": v_dst.name,
                "duration": real_vid_dur_us,
                "width": vid_w,
                "height": vid_h,
                "has_audio": bool(seg.get("has_embedded_audio", False)),
            })
            v_spd_id = _uid()
            speeds_mat.append({
                "id": v_spd_id,
                "type": "speed",
                "mode": 0,
                "speed": vid_speed,
                "curve_speed": None,
            })
            video_segments.append({
                "id": _uid(),
                "material_id": v_mat_id,
                "extra_material_refs": [v_spd_id],
                "source_timerange": {"start": 0, "duration": vid_src_range_us},
                "target_timerange": {"start": cursor_us, "duration": tgt_dur_us},
                "clip": dict(clip_obj),
                "uniform_scale": dict(uniform_scale_obj),
                "volume": (
                    float(seg["embedded_audio_volume"])
                    if (seg.get("has_embedded_audio") and seg.get("embedded_audio_volume") is not None)
                    else (eff_vol if seg.get("has_embedded_audio") else 0.0)
                ),
                "speed": vid_speed,
                "visible": True,
            })

            # Separate Voice Audio track for Beats
            a_src = Path(str(seg.get("audio_path") or ""))
            if a_src.is_file():
                a_dst = res_dir / f"voice_{idx:03d}{a_src.suffix}"
                shutil.copy2(a_src, a_dst)
                a_mat_id = _uid()
                audios_mat.append({
                    "id": a_mat_id,
                    "type": "extract_music",
                    "path": str(a_dst.resolve()),
                    "name": a_dst.name,
                    "duration": src_dur_us,
                })
                a_spd_id = _uid()
                speeds_mat.append({
                    "id": a_spd_id,
                    "type": "speed",
                    "mode": 0,
                    "speed": seg_eff_speed,
                    "curve_speed": None,
                })
                voice_segments.append({
                    "id": _uid(),
                    "material_id": a_mat_id,
                    "extra_material_refs": [a_spd_id],
                    "source_timerange": {"start": 0, "duration": src_dur_us},
                    "target_timerange": {"start": cursor_us, "duration": tgt_dur_us},
                    "volume": eff_vol,
                    "speed": seg_eff_speed,
                })

            frame_cursor += n_frames
            cursor_us = end_us
    else:
        v_src = Path(str(single_video_path))
        if not v_src.is_file():
            raise FileNotFoundError(f"Không tìm thấy video để bắn sang CapCut: {v_src}")
        v_dst = res_dir / v_src.name
        shutil.copy2(v_src, v_dst)
        from core.voice_engine import probe_audio_duration

        dur_us = _us(probe_audio_duration(v_dst) or 10.0)
        single_w, single_h = _probe_video_display_size(v_dst, fallback_w=canvas_width, fallback_h=canvas_height)
        v_mat_id = _uid()
        videos_mat.append({
            "id": v_mat_id,
            "type": "video",
            "path": str(v_dst.resolve()),
            "material_name": v_dst.name,
            "duration": dur_us,
            "width": single_w,
            "height": single_h,
            "has_audio": True,
        })
        video_segments.append({
            "id": _uid(),
            "material_id": v_mat_id,
            "source_timerange": {"start": 0, "duration": dur_us},
            "target_timerange": {"start": 0, "duration": dur_us},
            "volume": 1.0,
            "speed": 1.0,
            "visible": True,
        })
        cursor_us = dur_us

    # Real CapCut PC Captions (Phụ đề) track — prefers exact GPU Whisper word-aligned cues, falls back to SRT
    caption_cues = list(word_cues) if word_cues else (parse_srt_cues(srt_path) if (srt_path and Path(srt_path).is_file()) else [])
    if caption_cues:
        def _map_cue_time_us(t_sec: float) -> int:
            if not manifest_time_map:
                return max(0, min(cursor_us, _us(t_sec))) if cursor_us > 0 else max(0, _us(t_sec))
            t = max(0.0, float(t_sec))
            for n_s, n_e, a_s, a_e in manifest_time_map:
                if t <= n_e or (n_e <= n_s):
                    frac = 0.0 if n_e <= n_s else max(0.0, min(1.0, (t - n_s) / (n_e - n_s)))
                    return int(round(a_s + frac * (a_e - a_s)))
            return manifest_time_map[-1][3]

        now_ms = int(time.time() * 1000)
        cap_lang = language or "en-US"
        cap_group_id = f"{cap_lang}_{now_ms}"
        rec_task_id = f"{uuid.uuid4().hex[:24]}_8_0"
        sentence_list: list[dict[str, Any]] = []

        for cue in caption_cues:
            s_us = _map_cue_time_us(float(cue["start"]))
            e_us = _map_cue_time_us(float(cue["end"]))
            d_us = max(200_000, e_us - s_us)
            if cursor_us > 0 and s_us + d_us > cursor_us:
                d_us = max(66_666, cursor_us - s_us)
            s_ms = s_us // 1000
            d_ms = d_us // 1000
            t_mat_id = _uid()
            mat_obj, frag_words = _make_caption_material(
                mat_id=t_mat_id,
                text=cue["text"],
                duration_ms=d_ms,
                group_id=cap_group_id,
                recognize_task_id=rec_task_id,
                language=cap_lang,
                precomputed_words=cue.get("words"),
                precomputed_frag_words=cue.get("frag_words"),
            )
            texts_mat.append(mat_obj)
            anim_id = _uid()
            material_animations.append({
                "id": anim_id,
                "type": "sticker_animation",
                "animations": [],
                "multi_language_current": "none",
            })
            text_segments.append({
                "id": _uid(),
                "material_id": t_mat_id,
                "extra_material_refs": [anim_id],
                "source_timerange": None,
                "target_timerange": {"start": s_us, "duration": d_us},
                "render_index": 14000,
                "track_attribute": 0,
                "caption_info": None,
                "clip": {"transform": {"x": 0.0, "y": -0.78}, "scale": {"x": 1.0, "y": 1.0}, "rotation": 0.0, "alpha": 1.0},
                "visible": True,
            })
            abs_words = [
                {"start_time": s_ms + w["start_time"], "end_time": s_ms + w["end_time"], "text": w["text"]}
                for w in frag_words
            ]
            sentence_list.append({
                "attribute": {"event": "speech"},
                "bilingual_lan": "none",
                "start_time": s_ms,
                "end_time": s_ms + d_ms,
                "language_server_recognize": cap_lang,
                "language_user_select": cap_lang,
                "task_id": rec_task_id,
                "text": mat_obj["recognize_text"],
                "translation_text": "",
                "words": abs_words,
            })

        if sentence_list:
            subtitle_fragments.append({
                "start_time": 0,
                "end_time": cursor_us,
                "subtitle_cache_info": json.dumps({"sentence_list": sentence_list}, ensure_ascii=False),
                "key": uuid.uuid4().hex,
            })

    # Dedicated plain Text track (`flag=0`) above the timeline:
    # - When `part_markers` is provided (split_parts >= 2): spans each Part (`PART 1 — ...`, `PART 2 — ...?`).
    # - When `part_markers` is empty (split_parts == 0): still creates 1 full-timeline Title text bar so
    #   the editor always gets a ready-to-style Title overlay in CapCut PC!
    part_text_segments: list[dict[str, Any]] = []
    effective_markers = list(part_markers or [])
    is_part_split_track = bool(effective_markers)
    if not effective_markers and cursor_us > 0:
        clean_title_bar = re.sub(r"\s*\(v\d+\)\s*$", "", str(project_name or "")).replace("？", "?").strip()
        if clean_title_bar:
            effective_markers = [{
                "part_index": 1,
                "start": 0.0,
                "end": cursor_us / 1_000_000.0,
                "label": clean_title_bar,
            }]

    if effective_markers and cursor_us > 0:
        # Snap EVERY Part boundary to the EXACT integer microsecond boundary of `video_segments`:
        # 1) Prefer exact `start_seg_idx` / `end_seg_idx` from `part_splitter.py` (0us drift even over 500 clips).
        # 2) Fallback: ALWAYS snap to the nearest `video_segments` seam (no 500ms cap that previously caused
        #    1.5s–4.5s Part-text overhang and black frames at the start of Compound Clips!).
        vid_boundaries = sorted({
            0,
            cursor_us,
            *(int(vs["target_timerange"]["start"]) for vs in video_segments),
            *(int(vs["target_timerange"]["start"]) + int(vs["target_timerange"]["duration"]) for vs in video_segments),
        })

        def _snap_to_video_boundary(raw_us: int) -> int:
            if not vid_boundaries:
                return raw_us
            nearest = min(vid_boundaries, key=lambda b: abs(b - raw_us))
            # Multi-clip timelines MUST land strictly on a clip boundary so Compound Clip Part cuts
            # NEVER have a dangling Part text overhang creating black void frames!
            if len(video_segments) >= 2:
                return nearest
            return nearest if abs(nearest - raw_us) <= 500_000 else raw_us

        def _resolve_seg_boundary_us(seg_idx_val: Any, fallback_sec: float) -> int:
            if seg_idx_val is not None and video_segments:
                try:
                    si = int(seg_idx_val)
                    if si <= 0:
                        return 0
                    if si >= len(segment_manifest or []):
                        return cursor_us
                    if si in manifest_idx_to_vid_idx:
                        return int(video_segments[manifest_idx_to_vid_idx[si]]["target_timerange"]["start"])
                    if 0 <= si < len(video_segments):
                        return int(video_segments[si]["target_timerange"]["start"])
                except Exception:
                    pass
            return _snap_to_video_boundary(min(cursor_us, max(0, _us(fallback_sec))))

        snapped_spans: list[tuple[str, int, int]] = []
        for idx_pm, pm in enumerate(effective_markers):
            lbl = str(pm.get("label") or f"PART {pm.get('part_index', idx_pm + 1)}").strip()
            s_us = 0 if idx_pm == 0 else _resolve_seg_boundary_us(pm.get("start_seg_idx"), float(pm.get("start") or 0.0))
            if idx_pm == len(effective_markers) - 1:
                e_us = cursor_us
            else:
                e_us = _resolve_seg_boundary_us(pm.get("end_seg_idx"), float(pm.get("end") or 0.0))
                if e_us <= s_us:
                    e_us = min(cursor_us, s_us + 200_000)
            snapped_spans.append((lbl, s_us, e_us))

        # Guarantee contiguous exact seam: Part k end == Part k+1 start (0 gap, 0 overlap)
        for idx_pm in range(len(snapped_spans) - 1):
            lbl_a, s_a, e_a = snapped_spans[idx_pm]
            lbl_b, s_b, e_b = snapped_spans[idx_pm + 1]
            seam = s_b if s_b > s_a + 200_000 else e_a
            snapped_spans[idx_pm] = (lbl_a, s_a, seam)
            snapped_spans[idx_pm + 1] = (lbl_b, seam, max(seam + 200_000, e_b))

        # Clamp EVERY subtitle segment strictly inside its Part [s_p, e_p] so NO subtitle ever crosses
        # a Part seam or sticks out past the last video clip of Part k (which created 0.2s–0.8s black tails
        # when grouping Part 1/2/3 into Compound Clips in CapCut PC!).
        if text_segments and len(snapped_spans) >= 2:
            part_seams = [s_b for _, s_b, _ in snapped_spans[1:]]
            for ts in text_segments:
                tr = ts.get("target_timerange") or {}
                t_s = int(tr.get("start") or 0)
                t_d = int(tr.get("duration") or 0)
                t_e = t_s + t_d
                for seam_us in part_seams:
                    if t_s < seam_us < t_e:
                        if (t_s + t_e) * 0.5 < seam_us:
                            t_e = seam_us
                        else:
                            t_s = seam_us
                t_s = max(0, min(cursor_us - 66_666, t_s))
                t_e = max(t_s + 66_666, min(cursor_us, t_e))
                tr["start"] = t_s
                tr["duration"] = max(66_666, t_e - t_s)

        for lbl, s_us, e_us in snapped_spans:
            d_us = max(200_000, e_us - s_us)
            p_mat_id = _uid()
            texts_mat.append(_make_part_marker_material(p_mat_id, lbl))
            p_anim_id = _uid()
            material_animations.append({
                "id": p_anim_id,
                "type": "sticker_animation",
                "animations": [],
                "multi_language_current": "none",
            })
            part_text_segments.append({
                "id": _uid(),
                "material_id": p_mat_id,
                "extra_material_refs": [p_anim_id],
                "source_timerange": None,
                "target_timerange": {"start": s_us, "duration": d_us},
                "render_index": 15000,
                "track_attribute": 0,
                "caption_info": None,
                "clip": {"transform": {"x": 0.0, "y": 0.76}, "scale": {"x": 1.0, "y": 1.0}, "rotation": 0.0, "alpha": 1.0},
                "visible": True,
            })

    tracks: list[dict[str, Any]] = [
        {"id": _uid(), "type": "video", "attribute": 0, "flag": 0, "name": "", "is_default_name": True, "segments": video_segments},
    ]

    # Automatic smooth Flash (0.16s soft white) + Whoosh SFX (0.36s) right on the seam after a Flash-Forward Hook!
    first_seg_meta = (segment_manifest[0] if (mode == "multi_track" and segment_manifest) else {}) or {}
    is_leading_hook = str(first_seg_meta.get("role") or first_seg_meta.get("kind") or "").strip().lower() in (
        "hook_flash",
        "flash_forward",
        "hook",
    )
    if is_leading_hook and len(video_segments) >= 2:
        hook_cut_us = int(video_segments[1]["target_timerange"]["start"])
        if hook_cut_us >= 300_000:
            try:
                # 1) Soft Flash overlay PNG (0.16s centered on hook_cut_us, alpha=0.38)
                flash_png = _write_flash_overlay_png(res_dir / "hook_flash.png")
                fl_mat_id = _uid()
                videos_mat.append({
                    "id": fl_mat_id,
                    "type": "photo",
                    "path": str(flash_png.resolve()),
                    "material_name": flash_png.name,
                    "duration": 10_800_000_000,
                    "width": 16,
                    "height": 16,
                    "has_audio": False,
                })
                fl_start = max(0, hook_cut_us - 80_000)
                fl_dur = min(160_000, max(60_000, cursor_us - fl_start))
                tracks.append({
                    "id": _uid(),
                    "type": "video",
                    "attribute": 0,
                    "flag": 0,
                    "name": "Hook Flash",
                    "is_default_name": False,
                    "segments": [{
                        "id": _uid(),
                        "material_id": fl_mat_id,
                        "extra_material_refs": [],
                        "source_timerange": {"start": 0, "duration": fl_dur},
                        "target_timerange": {"start": fl_start, "duration": fl_dur},
                        "render_index": 12000,
                        "clip": {"scale": {"x": 2.0, "y": 2.0}, "rotation": 0.0, "transform": {"x": 0.0, "y": 0.0}, "flip": {"horizontal": False, "vertical": False}, "alpha": 0.38},
                        "uniform_scale": {"on": False, "value": 1.0},
                        "volume": 0.0,
                        "speed": 1.0,
                        "visible": True,
                    }],
                })

                # 2) Cinematic Whoosh SFX WAV (0.36s centered on hook_cut_us)
                whoosh_wav = _synthesize_hook_whoosh_wav(res_dir / "sfx_hook_whoosh.wav", duration_sec=0.36)
                wh_mat_id = _uid()
                audios_mat.append({
                    "id": wh_mat_id,
                    "type": "sound",
                    "path": str(whoosh_wav.resolve()),
                    "name": whoosh_wav.name,
                    "duration": 360_000,
                })
                wh_start = max(0, hook_cut_us - 180_000)
                wh_dur = min(360_000, max(120_000, cursor_us - wh_start))
                tracks.append({
                    "id": _uid(),
                    "type": "audio",
                    "attribute": 0,
                    "flag": 0,
                    "name": "Hook Whoosh",
                    "is_default_name": False,
                    "segments": [{
                        "id": _uid(),
                        "material_id": wh_mat_id,
                        "extra_material_refs": [],
                        "source_timerange": {"start": 0, "duration": wh_dur},
                        "target_timerange": {"start": wh_start, "duration": wh_dur},
                        "volume": 0.55,
                        "speed": 1.0,
                        "visible": True,
                    }],
                })
            except Exception:
                pass

    if voice_segments:
        tracks.append({"id": _uid(), "type": "audio", "attribute": 0, "flag": 0, "name": "", "is_default_name": True, "segments": voice_segments})
    if text_segments:
        # flag=1 is CapCut PC's dedicated Subtitle/Captions track flag (flag=0 = plain Text!)
        tracks.append({"id": _uid(), "type": "text", "attribute": 0, "flag": 1, "name": "", "is_default_name": True, "segments": text_segments})
    if part_text_segments:
        track_lbl = "Part Markers" if is_part_split_track else "Title"
        tracks.append({"id": _uid(), "type": "text", "attribute": 0, "flag": 0, "name": track_lbl, "is_default_name": False, "segments": part_text_segments})

    draft_id = _uid()
    now_us = int(time.time() * 1_000_000)

    draft_content = {
        "id": draft_id,
        "version": 360000,
        "new_version": "183.0.0",
        "fps": float(fps),
        "duration": cursor_us,
        "canvas_config": {"width": canvas_width, "height": canvas_height, "ratio": canvas_ratio},
        "extra_info": {
            "subtitle_fragment_info_list": subtitle_fragments,
        },
        "materials": {
            "videos": videos_mat,
            "audios": audios_mat,
            "texts": texts_mat,
            "speeds": speeds_mat,
            "material_animations": material_animations,
            "effects": [],
            "stickers": [],
            "transitions": [],
        },
        "tracks": tracks,
    }

    draft_meta = {
        "draft_id": draft_id,
        "draft_name": draft_dir.name,
        "draft_fold_path": str(draft_dir.resolve()),
        "draft_root_path": str(root.resolve()),
        "tm_draft_create": now_us,
        "tm_draft_modified": now_us,
        "tm_duration": cursor_us,
        "draft_is_invisible": False,
        "draft_removable_storage_device": "",
    }

    (draft_dir / "draft_content.json").write_text(json.dumps(draft_content, ensure_ascii=False, indent=2), encoding="utf-8")
    (draft_dir / "draft_meta_info.json").write_text(json.dumps(draft_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return draft_dir
