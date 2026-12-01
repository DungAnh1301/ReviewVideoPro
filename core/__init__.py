"""Reusable core engines ported from Video Summarizer Pro."""

import sys
from pathlib import Path

_CORE_DIR = str(Path(__file__).resolve().parent)
_ROOT_DIR = str(Path(__file__).resolve().parent.parent)
_CAPCUT_TTS_DIR = str(Path(__file__).resolve().parent.parent / "vendor" / "capcut_tts")

for _p in (_CORE_DIR, _ROOT_DIR, _CAPCUT_TTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
