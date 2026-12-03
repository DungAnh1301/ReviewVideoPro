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
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from review_engine.story_comprehension_engine import parse_srt_cues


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

    safe_name = "".join(c if c.isalnum() or c in ("_", "-", " ") else "_" for c in (project_name or "ReviewVideo")).strip()
    safe_name = safe_name[:48].strip() or "ReviewVideo"
    draft_dir = root / f"{safe_name}_{int(time.time()) % 10000}"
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
    cursor_us = 0

    if mode == "multi_track" and segment_manifest:
        from core.voice_engine import probe_audio_duration

        for idx, seg in enumerate(segment_manifest, start=1):
            src_dur_us = _us(seg.get("duration_sec", 0.0))
            if src_dur_us <= 0:
                continue
            tgt_dur_us = max(40_000, int(round(src_dur_us / eff_speed)))
            v_src = Path(str(seg.get("video_path") or ""))
            if not v_src.is_file():
                continue
            v_dst = res_dir / f"clip_{idx:03d}_{seg.get('kind', 'seg')}{v_src.suffix}"
            shutil.copy2(v_src, v_dst)

            # Anti-Freeze-Frame Shield for CapCut PC:
            # Probe the ACTUAL duration of the rendered video clip. If it is ever shorter than the
            # beat audio duration (`src_dur_us`), adjust ONLY this video clip's speed so its real frames
            # stretch smoothly across `tgt_dur_us` instead of freezing on the last frame!
            probed_vid_sec = probe_audio_duration(v_dst)
            real_vid_dur_us = _us(probed_vid_sec) if (probed_vid_sec and probed_vid_sec > 0.1) else src_dur_us
            if real_vid_dur_us < src_dur_us - 40_000:
                vid_src_range_us = real_vid_dur_us
                vid_speed = round(max(0.25, min(2.0, real_vid_dur_us / max(40_000, tgt_dur_us))), 4)
            else:
                vid_src_range_us = min(src_dur_us, real_vid_dur_us)
                vid_speed = eff_speed

            v_mat_id = _uid()
            videos_mat.append({
                "id": v_mat_id,
                "type": "video",
                "path": str(v_dst.resolve()),
                "material_name": v_dst.name,
                "duration": real_vid_dur_us,
                "width": 1920,
                "height": 1080,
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
                "volume": eff_vol if seg.get("has_embedded_audio") else 0.0,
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
                    "speed": eff_speed,
                    "curve_speed": None,
                })
                voice_segments.append({
                    "id": _uid(),
                    "material_id": a_mat_id,
                    "extra_material_refs": [a_spd_id],
                    "source_timerange": {"start": 0, "duration": src_dur_us},
                    "target_timerange": {"start": cursor_us, "duration": tgt_dur_us},
                    "volume": eff_vol,
                    "speed": eff_speed,
                })

            cursor_us += tgt_dur_us
    else:
        v_src = Path(str(single_video_path))
        if not v_src.is_file():
            raise FileNotFoundError(f"Không tìm thấy video để bắn sang CapCut: {v_src}")
        v_dst = res_dir / v_src.name
        shutil.copy2(v_src, v_dst)
        from core.voice_engine import probe_audio_duration

        dur_us = _us(probe_audio_duration(v_dst) or 10.0)
        v_mat_id = _uid()
        videos_mat.append({
            "id": v_mat_id,
            "type": "video",
            "path": str(v_dst.resolve()),
            "material_name": v_dst.name,
            "duration": dur_us,
            "width": canvas_width,
            "height": canvas_height,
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
        now_ms = int(time.time() * 1000)
        cap_lang = language or "en-US"
        cap_group_id = f"{cap_lang}_{now_ms}"
        rec_task_id = f"{uuid.uuid4().hex[:24]}_8_0"
        sentence_list: list[dict[str, Any]] = []

        for cue in caption_cues:
            s_us = _us(cue["start"])
            d_us = max(200_000, _us(cue["end"] - cue["start"]))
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

    tracks: list[dict[str, Any]] = [
        {"id": _uid(), "type": "video", "attribute": 0, "flag": 0, "name": "", "is_default_name": True, "segments": video_segments},
    ]
    if voice_segments:
        tracks.append({"id": _uid(), "type": "audio", "attribute": 0, "flag": 0, "name": "", "is_default_name": True, "segments": voice_segments})
    if text_segments:
        # flag=1 is CapCut PC's dedicated Subtitle/Captions track flag (flag=0 = plain Text!)
        tracks.append({"id": _uid(), "type": "text", "attribute": 0, "flag": 1, "name": "", "is_default_name": True, "segments": text_segments})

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
