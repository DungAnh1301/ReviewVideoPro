"""Atomic JSON configuration & path manager for ReviewVideo Pro."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
TEMP_DIR = ROOT_DIR / "temp"
OUTPUT_DIR = ROOT_DIR / "output"
FORMS_DIR = ROOT_DIR / "forms"
CONFIG_PATH = ROOT_DIR / "config.json"

DEFAULT_CONFIG: dict[str, Any] = {
    "default_form": "youtube_16x9_review",
    "default_voice_provider": "capcut",
    "default_voice_id": "BV421_vivn_streaming",
    "default_language": "vi",
    "default_target_duration_sec": 180,
    "ai_backend": "agy",  # agy | codex | custom:<id> | gemini | openai
    "ai_fallback_mode": "auto",  # auto = preflight + tự chuyển AI dự phòng theo job | strict = chỉ dùng AI đã chọn
    "custom_providers": [],  # API OpenAI-compatible riêng: [{id, name, base_url, api_key, model}]
    "agy_preferred_model": "auto:hydrogen",
    "gemini_api_key": "",
    "gemini_model": "gemini-2.5-flash",
    "openai_api_key": "",
    "openai_model": "gpt-4o-mini",
    "use_firefox_cookies": False,
    "youtube_cookie_file": "",
    "capcut_drafts_dir": str(Path(os.environ.get("LOCALAPPDATA", "")) / "CapCut" / "User Data" / "Projects" / "com.lveditor.draft"),
    "whisper_model": "small",
    "whisper_device": "auto",
    "cleanup_temp_on_success": False,
}


def atomic_write_json(path: Path | str, data: Any) -> None:
    """Write JSON atomically via .tmp + os.replace to prevent corruption."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, target)


def load_config(path: Path | str = CONFIG_PATH) -> dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    p = Path(path)
    if p.is_file():
        try:
            with open(p, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                cfg.update(loaded)
        except Exception:
            pass
    for d in (DATA_DIR, TEMP_DIR, OUTPUT_DIR, FORMS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    return cfg


def save_config(cfg: dict[str, Any], path: Path | str = CONFIG_PATH) -> None:
    merged = dict(DEFAULT_CONFIG)
    merged.update(cfg or {})
    atomic_write_json(path, merged)


def get_config_value(key: str, default: Any = None) -> Any:
    return load_config().get(key, default)
