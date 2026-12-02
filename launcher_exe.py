"""Lightweight native Windows GUI launcher for ReviewVideo Pro (works on ANY fresh PC)."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path


def _msg_error(title: str, text: str) -> None:
    try:
        ctypes.windll.user32.MessageBoxW(0, text, title, 0x10)
    except Exception:
        pass


def _msg_yes_no(title: str, text: str) -> bool:
    try:
        return ctypes.windll.user32.MessageBoxW(0, text, title, 0x24) == 6  # IDYES = 6
    except Exception:
        return False


def _find_project_root() -> Path | None:
    # 1. Prefer the folder containing ReviewVideoPro.exe (portable on any PC!)
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        if (exe_dir / "app_gui.py").is_file():
            return exe_dir
    here = Path(__file__).resolve().parent
    if (here / "app_gui.py").is_file():
        return here
    # 2. Fallback to developer workspace on primary PC
    dev_root = Path(r"E:\reviewVideo")
    if (dev_root / "app_gui.py").is_file():
        return dev_root
    return None


def _has_pyside6(py_exe: str) -> bool:
    try:
        py_console = py_exe[:-5] + ".exe" if py_exe.lower().endswith("pythonw.exe") and os.path.isfile(py_exe[:-5] + ".exe") else py_exe
        r = subprocess.run(
            [py_console, "-c", "import PySide6"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=8,
            creationflags=0x08000000 if os.name == "nt" else 0,
        )
        return r.returncode == 0
    except Exception:
        return False


def main() -> int:
    root = _find_project_root()
    if not root:
        _msg_error("ReviewVideo Pro", "Không tìm thấy file app_gui.py cạnh ReviewVideoPro.exe.")
        return 1

    py_candidates = [
        root / "runtime" / "venv" / "Scripts" / "pythonw.exe",
        root / "runtime" / "python" / "pythonw.exe",
        Path(shutil.which("pythonw") or ""),
        Path(shutil.which("python") or ""),
    ]
    py_exe = ""
    for c in py_candidates:
        if c and str(c) and c.is_file() and _has_pyside6(str(c)):
            py_exe = str(c)
            break

    if not py_exe:
        installer = root / "CAI_DAT_MAY_MOI.bat"
        if installer.is_file():
            ok = _msg_yes_no(
                "ReviewVideo Pro — Máy mới chưa cài môi trường",
                "Máy này chưa cài Python / thư viện PySide6 cho ReviewVideo Pro.\n\n"
                "Bấm YES để tự động chạy CAI_DAT_MAY_MOI.bat (chỉ cần chạy 1 lần duy nhất, mất ~2 phút)!",
            )
            if ok:
                subprocess.Popen(["cmd", "/c", str(installer)], cwd=str(root))
            return 0
        _msg_error(
            "ReviewVideo Pro",
            "Máy chưa cài Python hoặc thư viện PySide6.\nHãy chạy file CAI_DAT_MAY_MOI.bat trong thư mục app trước!",
        )
        return 1

    env = os.environ.copy()
    bin_dir = str(root / "bin")
    local_app = Path(os.environ.get("LOCALAPPDATA", ""))
    user_prof = Path(os.environ.get("USERPROFILE", ""))
    extra_bins = [
        bin_dir,
        str(local_app / "Microsoft" / "WinGet" / "Links"),
        str(user_prof / ".deno" / "bin"),
        r"C:\Program Files\nodejs",
        str(Path(os.environ.get("APPDATA", "")) / "npm"),
    ]
    env["PATH"] = ";".join(extra_bins) + ";" + env.get("PATH", "")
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
