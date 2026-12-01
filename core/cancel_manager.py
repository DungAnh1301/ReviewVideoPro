"""Thread-safe cooperative cancellation & active subprocess termination for instant Stop."""

from __future__ import annotations

import subprocess
import threading

_lock = threading.Lock()
_cancelled = threading.Event()
_active_procs: set[subprocess.Popen] = set()


def reset_cancel() -> None:
    """Clear cancellation flag before starting a new run."""
    _cancelled.clear()


def is_cancelled() -> bool:
    return _cancelled.is_set()


def check_cancelled() -> None:
    if _cancelled.is_set():
        raise InterruptedError("Đã dừng theo yêu cầu người dùng.")


def register_proc(proc: subprocess.Popen) -> None:
    with _lock:
        _active_procs.add(proc)
    if _cancelled.is_set():
        _kill_proc(proc)


def unregister_proc(proc: subprocess.Popen) -> None:
    with _lock:
        _active_procs.discard(proc)


def _kill_proc(proc: subprocess.Popen) -> None:
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
    except Exception:
        pass


def request_cancel() -> int:
    """Signal cancellation and immediately terminate all active child subprocesses (ffmpeg/agy)."""
    _cancelled.set()
    with _lock:
        procs = list(_active_procs)
    killed = 0
    for p in procs:
        if p.poll() is None:
            _kill_proc(p)
            killed += 1
    return killed
