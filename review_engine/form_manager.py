"""Multi-configuration Video Form manager + CapCut draft_content.json importer.

A Form defines the visual/audio presentation template (aspect ratio, resolution,
crop/blur layout, CapCut color preset, subtitles, voice defaults, anti-Content-ID
micro-cut pacing) so users can create reusable channel/platform templates once
and run the automated pipeline across any video or queue.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from core.config_manager import FORMS_DIR, atomic_write_json

DEFAULT_FORM_SCHEMA: dict[str, Any] = {
    "name": "youtube_16x9_review",
    "description": "Form YouTube ngang 16:9 Full HD chuẩn Review Phim / Video / Câu Chuyện.",
    "canvas": {
        "width": 1920,
        "height": 1080,
        "fps": 30,
        "fit_mode": "cover",  # cover | blur_bg | contain
        "blur_bg_sigma": 28,
        "crop_box": None,  # optional normalized [x, y, w, h] in 0..1
        "blur_masks": [],  # optional list of {"x":0..1, "y":0..1, "w":0..1, "h":0..1}
    },
    "voice": {
        "provider": "edge",  # edge | capcut
        "voice_id": "vi-VN-NamMinhNeural",
        "rate": 1.05,
        "language": "vi",
    },
    "content": {
        "target_duration_sec": 300,
        "allow_original_inserts": True,
        "max_original_inserts": 4,
    },
    "editing": {
        "min_shot_sec": 2.4,
        "max_shot_sec": 4.5,
        "zoom_min": 1.03,
        "zoom_max": 1.06,
        "speed_jitter_min": 1.02,
        "speed_jitter_max": 1.06,
        "mirror_probability": 0.25,
        "crossfade_sec": 0.0,
    },
    "color": {
        "capcut_look": "None",
        "adjust": {
            "brightness": 0,
            "contrast": 6,
            "saturation": 6,
            "sharpen": 10,
            "exposure": 0,
            "highlights": 0,
            "shadows": 0,
            "temp": 0,
            "hue": 0,
            "fade": 0,
            "vignette": 0,
        },
        "lut_path": "",
    },
    "subtitles": {
        "burn_in": True,
        "export_srt": True,
        "font_name": "Segoe UI",
        "font_size": 44,
        "primary_hex": "#FFFFFF",
        "outline_hex": "#000000",
        "outline_width": 3,
        "margin_v": 54,
        "max_chars_per_line": 52,
    },
    "audio": {
        "target_lufs": -14.0,
        "bgm_enabled": True,
        "bgm_volume_db": -22.0,
        "original_insert_volume_db": 0.0,
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def list_forms(forms_dir: Path = FORMS_DIR) -> list[dict[str, Any]]:
    forms_dir.mkdir(parents=True, exist_ok=True)
    result = []
    for p in sorted(forms_dir.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            canvas = data.get("canvas") or {}
            voice = data.get("voice") or {}
            result.append({
                "name": p.stem,
                "path": str(p),
                "description": data.get("description", ""),
                "resolution": f"{canvas.get('width', 1920)}x{canvas.get('height', 1080)}",
                "fit_mode": canvas.get("fit_mode", "cover"),
                "voice_id": voice.get("voice_id", ""),
            })
        except Exception:
            continue
    return result


def load_form(name_or_path: str, forms_dir: Path = FORMS_DIR) -> dict[str, Any]:
    p = Path(name_or_path)
    if not p.is_file():
        p = forms_dir / (name_or_path if name_or_path.endswith(".json") else f"{name_or_path}.json")
    if not p.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy Form '{name_or_path}'. Dùng 'python cli.py form list' để xem các form hiện có."
        )
    raw = json.loads(p.read_text(encoding="utf-8"))
    merged = _deep_merge(DEFAULT_FORM_SCHEMA, raw)
    merged["name"] = p.stem
    return merged


def save_form(form_data: dict[str, Any], name: str, forms_dir: Path = FORMS_DIR) -> Path:
    forms_dir.mkdir(parents=True, exist_ok=True)
    clean_name = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in name.strip()).strip("_")
    if not clean_name:
        raise ValueError("Tên Form không hợp lệ.")
    merged = _deep_merge(DEFAULT_FORM_SCHEMA, form_data)
    merged["name"] = clean_name
    out_path = forms_dir / f"{clean_name}.json"
    atomic_write_json(out_path, merged)
    return out_path


def import_capcut_draft_as_form(
    draft_path: str | Path,
    form_name: str,
    forms_dir: Path = FORMS_DIR,
) -> Path:
    """Import canvas, subtitle style, and basic color/audio settings from a CapCut PC draft_content.json."""
    p = Path(draft_path)
    if p.is_dir():
        p = p / "draft_content.json"
    if not p.is_file():
        raise FileNotFoundError(f"Không tìm thấy file CapCut draft_content.json tại: {p}")

    draft = json.loads(p.read_text(encoding="utf-8"))
    form = copy.deepcopy(DEFAULT_FORM_SCHEMA)
    form["name"] = form_name
    form["description"] = f"Imported from CapCut draft: {p.parent.name}"

    # 1. Canvas resolution & FPS
    canvas_cfg = draft.get("canvas_config") or {}
    w = int(canvas_cfg.get("width") or 1920)
    h = int(canvas_cfg.get("height") or 1080)
    fps = int(draft.get("fps") or 30)
    form["canvas"]["width"] = w
    form["canvas"]["height"] = h
    form["canvas"]["fps"] = max(24, min(60, fps))
    form["canvas"]["fit_mode"] = "blur_bg" if h > w else "cover"

    # 2. Extract first text/subtitle style if present
    materials = draft.get("materials") or {}
    texts = materials.get("texts") or []
    for t in texts:
        if not isinstance(t, dict):
            continue
        content_raw = t.get("content")
        if isinstance(content_raw, str) and content_raw.strip().startswith("{"):
            try:
                cobj = json.loads(content_raw)
                styles = cobj.get("styles") or []
                if styles and isinstance(styles[0], dict):
                    st = styles[0]
                    size = float(st.get("size") or 0)
                    if size > 0:
                        form["subtitles"]["font_size"] = max(24, min(96, int(round(size * 4.5))))
                    fill = (st.get("fill") or {}).get("content", {}).get("solid", {}).get("color")
                    if isinstance(fill, list) and len(fill) >= 3:
                        r, g, b = [max(0, min(255, int(round(float(x) * 255)))) for x in fill[:3]]
                        form["subtitles"]["primary_hex"] = f"#{r:02X}{g:02X}{b:02X}"
                    break
            except Exception:
                pass
        font_size = t.get("font_size")
        if font_size:
            form["subtitles"]["font_size"] = max(24, min(96, int(round(float(font_size) * 4.0))))
            break

    # 3. Extract CapCut color adjustments if present
    effects = materials.get("effects") or []
    for ef in effects:
        if not isinstance(ef, dict):
            continue
        etype = str(ef.get("type") or "").lower()
        val = ef.get("value")
        if val is None:
            continue
        try:
            scaled = int(round(float(val) * 50))
        except Exception:
            continue
        if "bright" in etype:
            form["color"]["adjust"]["brightness"] = scaled
        elif "contrast" in etype:
            form["color"]["adjust"]["contrast"] = scaled
        elif "saturat" in etype:
            form["color"]["adjust"]["saturation"] = scaled
        elif "sharp" in etype:
            form["color"]["adjust"]["sharpen"] = abs(scaled)

    # Adjust subtitle wrap width for vertical vs horizontal canvas
    if h > w:
        form["subtitles"]["max_chars_per_line"] = 28
        form["subtitles"]["margin_v"] = int(round(h * 0.18))
    else:
        form["subtitles"]["max_chars_per_line"] = 54
        form["subtitles"]["margin_v"] = int(round(h * 0.055))

    return save_form(form, form_name, forms_dir=forms_dir)
