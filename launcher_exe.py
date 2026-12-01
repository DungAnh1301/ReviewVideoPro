"""Lightweight native Windows GUI launcher for ReviewVideo Pro (compiled to Desktop .exe)."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(r"E:\reviewVideo")


def _msg_error(title: str, text: str) -> None:
    try:
        ctypes.windll.user32.MessageBoxW(0, text, title, 0x10)
    except Exception:
        pass


def main() -> int:
    root = PROJECT_ROOT
    if not (root / "app_gui.py").is_file():
        exe_dir = Path(sys.executable).resolve().parent
        if (exe_dir / "app_gui.py").is_file():
            root = exe_dir
        else:
            _msg_error("ReviewVideo Pro", f"Không tìm thấy app_gui.py trong {root}")
            return 1

    # Prefer pythonw.exe (no console flash) from current Python installation
    py_candidates = [
        Path(r"C:\Users\DungAnh\AppData\Local\Programs\Python\Python313\pythonw.exe"),
        Path(shutil.which("pythonw") or ""),
        Path(shutil.which("python") or ""),
    ]
    py_exe = ""
    for c in py_candidates:
        if c and c.is_file():
            py_exe = str(c)
            break

    if not py_exe:
        _msg_error("ReviewVideo Pro", "Không tìm thấy Python trên máy.")
        return 1

    env = os.environ.copy()
    bin_dir = str(root / "bin")
    env["PATH"] = f"{bin_dir};{env.get('PATH', '')}"
    env["PYTHONUTF8"] = "1"

    subprocess.Popen(
        [py_exe, str(root / "app_gui.py")],
        cwd=str(root),
        env=env,
        creationflags=0x08000000 if os.name == "nt" else 0,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
