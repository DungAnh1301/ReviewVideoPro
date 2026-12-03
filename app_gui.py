#!/usr/bin/env python3
"""ReviewVideo Pro — Clean Modern PySide6 Studio.

Minimalist, clutter-free UI:
- Left Navigation Sidebar (Tạo Video | Cài Đặt | Status Pills | Open Output)
- Page 1 (Tạo Video):
    Left Card : YouTube Link(s), Country (default US), Duration %, CapCut Voice (AI Auto / Manual),
                4-Option Segmented Hook Bar (Không / Đầu / Giữa / Đầu + Giữa), Output Mode (MP4 / CapCut PC),
                Primary Run & Queue controls.
    Right Side: Clean Batch Queue + Color-Coded Live Progress & Error Log.
- Page 2 (Cài Đặt):
    1. Antigravity CLI (agy) ONLY — Login / Switch Account / Test Connection.
    2. YouTube Cookie — Clear 3-mode selector (Off / Firefox Auto + Login + Test / cookies.txt + Browse + Test).
    3. CapCut PC Drafts Folder — Path + Browse + Open.
"""

from __future__ import annotations

import html
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def _resolve_project_root() -> Path:
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        if (exe_dir / "review_engine").is_dir():
            return exe_dir
        default_ws = Path(r"E:\reviewVideo")
        if (default_ws / "review_engine").is_dir():
            return default_ws
        return exe_dir
    return Path(__file__).resolve().parent


PROJECT_ROOT = _resolve_project_root()
os.chdir(str(PROJECT_ROOT))
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "core"), str(PROJECT_ROOT / "vendor" / "capcut_tts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import core  # noqa: E402
from core import hardware_manager  # noqa: E402
from core.antigravity_processor import AntigravityProcessor  # noqa: E402
from core.batch_queue import JobQueue  # noqa: E402
from core.config_manager import DATA_DIR, OUTPUT_DIR, load_config, save_config  # noqa: E402
from core.voice_engine import VoiceEngine, list_capcut_voices  # noqa: E402
from review_engine.capcut_draft_exporter import default_capcut_drafts_dir, scan_capcut_draft_folders  # noqa: E402
from review_engine.pipeline import ReviewPipeline  # noqa: E402
from studios.frame_studio import FrameStudioDialog, format_frame_summary, normalize_frame_transform  # noqa: E402

from PySide6.QtCore import Qt, QThread, QTimer, Signal  # noqa: E402
from PySide6.QtGui import QFont, QIcon  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

COUNTRIES = [
    ("🇺🇸 United States (US)", "en-US"),
    ("🇻🇳 Việt Nam (VN)", "vi-VN"),
    ("🇯🇵 Japan (JP)", "ja-JP"),
    ("🇨🇳 China (CN)", "zh-CN"),
    ("🇪🇸 Spain / Latin (ES)", "es-ES"),
    ("🇩🇪 Germany (DE)", "de-DE"),
    ("🇫🇷 France (FR)", "fr-FR"),
    ("🇹🇭 Thailand (TH)", "th-TH"),
    ("🇮🇩 Indonesia (ID)", "id-ID"),
    ("🇧🇷 Brazil (BR)", "pt-BR"),
]

MODERN_QSS = """
QMainWindow, QWidget {
    background-color: #0d0f14;
    color: #e4e7ef;
    font-family: "Segoe UI", sans-serif;
    font-size: 13px;
}
QLabel {
    background: transparent;
}
QFrame#Sidebar {
    background-color: #11141c;
    border-right: 1px solid #1e2330;
}
QFrame#Card {
    background-color: #141821;
    border: 1px solid #222736;
    border-radius: 10px;
}
QLabel#SectionTitle {
    color: #f8fafc;
    font-size: 14px;
    font-weight: 700;
}
QLabel#FieldLabel {
    color: #cbd5e1;
    font-size: 12.5px;
    font-weight: 600;
}
QLabel#SubtleHint {
    color: #94a3b8;
    font-size: 12px;
}
QCheckBox {
    background: transparent;
    color: #e2e8f0;
    spacing: 9px;
    font-size: 13px;
    font-weight: 600;
    padding: 3px 0px;
}
QCheckBox::indicator {
    width: 18px;
    height: 18px;
    border-radius: 5px;
    border: 2px solid #94a3b8;
    background-color: #0b0d12;
}
QCheckBox::indicator:hover {
    border: 2px solid #60a5fa;
    background-color: #172033;
}
QCheckBox::indicator:checked {
    border: 2px solid #60a5fa;
    background-color: #2563eb;
    image: url("__CHECK_ICON_PATH__");
}
QCheckBox::indicator:checked:hover {
    background-color: #1d4ed8;
    border-color: #93c5fd;
}
QCheckBox:disabled {
    color: #64748b;
}
QCheckBox::indicator:disabled {
    border-color: #334155;
    background-color: #11141c;
}
QRadioButton {
    background: transparent;
    color: #e2e8f0;
    spacing: 8px;
    font-weight: 600;
}
QRadioButton::indicator {
    width: 16px;
    height: 16px;
    border-radius: 9px;
    border: 2px solid #94a3b8;
    background-color: #0b0d12;
}
QRadioButton::indicator:checked {
    border: 2px solid #60a5fa;
    background-color: #2563eb;
}
QScrollBar:vertical {
    background: #0d0f14;
    width: 8px;
    margin: 0px;
}
QScrollBar::handle:vertical {
    background: #2b3347;
    border-radius: 4px;
    min-height: 28px;
}
QScrollBar::handle:vertical:hover {
    background: #3b4660;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
QPushButton#NavBtn {
    background: transparent;
    border: none;
    border-radius: 8px;
    text-align: left;
    padding: 10px 14px;
    color: #94a3b8;
    font-size: 13.5px;
    font-weight: 600;
}
QPushButton#NavBtn:hover {
    background-color: #1a1f2c;
    color: #e2e8f0;
}
QPushButton#NavBtn:checked {
    background-color: #1e3a8a;
    color: #ffffff;
}
QPushButton {
    background-color: #1e2433;
    border: 1px solid #2d3548;
    border-radius: 7px;
    padding: 7px 13px;
    color: #e2e8f0;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #283044;
    border-color: #3b4660;
}
QPushButton:disabled {
    background-color: #161a24;
    color: #475569;
    border-color: #1f2433;
}
QPushButton#PrimaryBtn {
    background-color: #2563eb;
    border: 1px solid #3b82f6;
    color: #ffffff;
    padding: 9px 16px;
    font-size: 13.5px;
}
QPushButton#PrimaryBtn:hover { background-color: #1d4ed8; }
QPushButton#SuccessBtn {
    background-color: #059669;
    border: 1px solid #10b981;
    color: #ffffff;
}
QPushButton#SuccessBtn:hover { background-color: #047857; }
QPushButton#DangerBtn {
    background-color: #991b1b;
    border: 1px solid #dc2626;
    color: #fee2e2;
}
QPushButton#DangerBtn:hover { background-color: #b91c1c; }
QPushButton#PillBtn {
    background-color: #11141c;
    border: 1px solid #272e3f;
    border-radius: 6px;
    padding: 6px 10px;
    color: #94a3b8;
    font-weight: 600;
}
QPushButton#PillBtn:hover {
    color: #e2e8f0;
    border-color: #3b4660;
}
QPushButton#PillBtn:checked {
    background-color: #2563eb;
    border-color: #3b82f6;
    color: #ffffff;
}
QPushButton#QuickPct {
    background-color: #11141c;
    border: 1px solid #272e3f;
    border-radius: 5px;
    padding: 4px 8px;
    color: #94a3b8;
    font-size: 12px;
}
QPushButton#QuickPct:hover {
    background-color: #2563eb;
    color: #ffffff;
    border-color: #3b82f6;
}
QLineEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #0b0d12;
    border: 1px solid #262c3d;
    border-radius: 7px;
    padding: 6px 10px;
    min-height: 20px;
    color: #f1f5f9;
}
QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1px solid #3b82f6;
}
QComboBox:disabled {
    background-color: #11141c;
    color: #475569;
}
QTableWidget {
    background-color: #0b0d12;
    border: 1px solid #222736;
    border-radius: 7px;
    gridline-color: #1a1f2b;
    selection-background-color: #1e3a8a;
}
QHeaderView::section {
    background-color: #161b26;
    color: #94a3b8;
    padding: 6px 8px;
    border: none;
    border-bottom: 1px solid #222736;
    font-weight: 600;
    font-size: 12px;
}
QProgressBar {
    border: none;
    border-radius: 4px;
    background-color: #1c212e;
    height: 8px;
    text-align: center;
}
QProgressBar::chunk {
    background-color: #3b82f6;
    border-radius: 4px;
}
QTextEdit#LogView {
    background-color: #090b10;
    border: 1px solid #1f2433;
    border-radius: 7px;
    font-family: Consolas, "Cascadia Mono", monospace;
    font-size: 12px;
    padding: 6px;
}
"""


def _make_card() -> tuple[QFrame, QVBoxLayout]:
    card = QFrame()
    card.setObjectName("Card")
    lay = QVBoxLayout(card)
    lay.setContentsMargins(16, 14, 16, 14)
    lay.setSpacing(10)
    return card, lay


def _lbl(text: str, obj_name: str = "FieldLabel") -> QLabel:
    w = QLabel(text)
    w.setObjectName(obj_name)
    if obj_name in ("SubtleHint", "FieldLabel"):
        w.setWordWrap(True)
    return w


class QtLogHandler(logging.Handler):
    def __init__(self, emit_fn):
        super().__init__()
        self._emit = emit_fn

    def emit(self, record):
        try:
            self._emit(self.format(record), record.levelno)
        except Exception:
            pass


FIREFOX_DEDICATED_PROFILE = DATA_DIR / "firefox_cookie_profile"


def _write_clean_firefox_prefs(profile_dir: Path) -> None:
    """Suppress Firefox first-run Welcome/Terms/Default-Browser popups in our isolated profile."""
    prefs = (
        'user_pref("browser.aboutwelcome.enabled", false);\n'
        'user_pref("trailhead.firstrun.didSeeAboutWelcome", true);\n'
        'user_pref("datareporting.policy.firstRunURL", "");\n'
        'user_pref("datareporting.policy.dataSubmissionPolicyAcceptedVersion", 2);\n'
        'user_pref("datareporting.policy.dataSubmissionPolicyNotifiedTime", "1700000000000");\n'
        'user_pref("browser.shell.checkDefaultBrowser", false);\n'
        'user_pref("browser.startup.homepage_override.mstone", "ignore");\n'
        'user_pref("toolkit.telemetry.reportingpolicy.firstRun", false);\n'
    )
    (profile_dir / "user.js").write_text(prefs, encoding="utf-8")


def _export_firefox_youtube_cookies(out_path: Path, profile_dir: Path | None = None) -> tuple[bool, int, list[str]]:
    """Safely read YouTube cookies from isolated Firefox profile (copies sqlite+WAL to avoid lock)."""
    import sqlite3

    if profile_dir is None:
        return False, 0, []

    db_src = profile_dir / "cookies.sqlite"
    if not db_src.is_file():
        return False, 0, []

    tmp_dir = Path(tempfile.mkdtemp(prefix="rvp_ff_ck_"))
    try:
        for fname in ("cookies.sqlite", "cookies.sqlite-wal", "cookies.sqlite-shm"):
            fp = profile_dir / fname
            if fp.is_file():
                shutil.copy2(fp, tmp_dir / fname)

        conn = sqlite3.connect(str(tmp_dir / "cookies.sqlite"), timeout=5)
        try:
            cur = conn.execute(
                "SELECT host, path, isSecure, expiry, name, value FROM moz_cookies "
                "WHERE host LIKE '%youtube.com%' OR host LIKE '%google.com%' OR host LIKE '%googlevideo.com%'"
            )
            rows = cur.fetchall()
        finally:
            conn.close()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    yt_auth = sorted(
        {str(r[4]) for r in rows if "youtube.com" in str(r[0])}
        & {"SID", "SAPISID", "HSID", "LOGIN_INFO", "__Secure-3PSID"}
    )
    if len(yt_auth) < 2:
        return False, len(rows), yt_auth

    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Netscape HTTP Cookie File", "# Exported from dedicated isolated Firefox profile by ReviewVideo Pro"]
    for host, path, is_sec, expiry, name, val in rows:
        domain = str(host or "")
        flag = "TRUE" if domain.startswith(".") else "FALSE"
        p_str = str(path or "/")
        sec_str = "TRUE" if int(is_sec or 0) else "FALSE"
        exp_val = int(expiry or 0)
        if exp_val > 10_000_000_000:
            exp_val //= 1000
        exp_str = str(exp_val)
        lines.append(f"{domain}\t{flag}\t{p_str}\t{sec_str}\t{exp_str}\t{name}\t{val}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True, len(rows), yt_auth


def _kill_only_profile_firefox(profile_dir: Path) -> None:
    """Terminate ONLY the Firefox process running our dedicated profile (never touches personal Firefox)."""
    prof_marker = str(profile_dir.resolve()).replace("'", "''")
    ps_cmd = (
        f"Get-CimInstance Win32_Process -Filter \"Name='firefox.exe'\" | "
        f"Where-Object {{ $_.CommandLine -like '*{prof_marker}*' }} | "
        f"ForEach-Object {{ Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }}"
    )
    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
            creationflags=0x08000000 if os.name == "nt" else 0,
        )
    except Exception:
        pass


def _find_firefox_exe() -> str:
    candidates = [
        r"C:\Program Files\Mozilla Firefox\firefox.exe",
        r"C:\Program Files (x86)\Mozilla Firefox\firefox.exe",
        str(Path(os.environ.get("LOCALAPPDATA", "")) / "Mozilla Firefox" / "firefox.exe"),
        str(PROJECT_ROOT / "runtime" / "firefox" / "firefox.exe"),
        shutil.which("firefox") or "",
    ]
    return next((c for c in candidates if c and os.path.isfile(c)), "")


def _install_firefox_silently(status_cb) -> str:
    """Auto-download & silently install official Firefox 64-bit on Windows if not present."""
    winget = shutil.which("winget")
    if winget:
        status_cb("⬇️ Máy chưa có Firefox — đang tự động cài Firefox qua winget...")
        try:
            subprocess.run(
                [
                    winget, "install", "-e", "--id", "Mozilla.Firefox",
                    "--silent", "--accept-package-agreements", "--accept-source-agreements",
                ],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300,
                creationflags=0x08000000 if os.name == "nt" else 0,
            )
            ff = _find_firefox_exe()
            if ff:
                return ff
        except Exception:
            pass

    import requests

    status_cb("⬇️ Đang tải bộ cài Firefox chính thức từ Mozilla...")
    installer_path = Path(tempfile.gettempdir()) / "FirefoxSetup_ReviewVideoPro.exe"
    url = "https://download.mozilla.org/?product=firefox-latest-ssl&os=win64&lang=en-US"
    with requests.get(url, stream=True, timeout=180) as r:
        r.raise_for_status()
        with open(installer_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)

    status_cb("⚙️ Đang tự động cài đặt Firefox (chờ khoảng 20–40 giây)...")
    subprocess.run(
        [str(installer_path), "/S"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300,
        creationflags=0x08000000 if os.name == "nt" else 0,
    )
    try:
        installer_path.unlink()
    except OSError:
        pass
    return _find_firefox_exe()


class FirefoxCookieWorker(QThread):
    status_update = Signal(str)
    finished_result = Signal(bool, str, str)  # ok, message, saved_cookie_path

    def __init__(self, out_path: Path, reset_profile: bool = True):
        super().__init__()
        self.out_path = out_path
        self.reset_profile = reset_profile

    def run(self):
        import time

        profile_dir = FIREFOX_DEDICATED_PROFILE
        _kill_only_profile_firefox(profile_dir)
        time.sleep(0.5)
        if self.reset_profile and profile_dir.exists():
            shutil.rmtree(profile_dir, ignore_errors=True)
        profile_dir.mkdir(parents=True, exist_ok=True)
        _write_clean_firefox_prefs(profile_dir)

        ff = _find_firefox_exe()
        if not ff:
            try:
                ff = _install_firefox_silently(self.status_update.emit)
            except Exception as exc:
                self.finished_result.emit(False, f"Tự cài Firefox thất bại: {exc}", "")
                return
        if not ff:
            self.finished_result.emit(False, "Không thể cài đặt hoặc tìm thấy firefox.exe trên máy.", "")
            return

        # Launch isolated clean Firefox directly to YouTube Sign-In (no welcome screen, no proc.poll false exit!)
        self.status_update.emit("🦊 Đang mở Firefox Profile riêng tới trang đăng nhập YouTube... Đăng nhập xong tool sẽ TỰ TẮT & lấy Cookie!")
        subprocess.Popen([
            ff,
            "-new-instance",
            "-profile",
            str(profile_dir.resolve()),
            "https://accounts.google.com/ServiceLogin?service=youtube&continue=https://www.youtube.com/",
        ])

        deadline = time.time() + 300.0
        while time.time() < deadline:
            time.sleep(2.5)
            try:
                ok, count, auth = _export_firefox_youtube_cookies(self.out_path, profile_dir=profile_dir)
                if ok:
                    # Wait 2s for Firefox to finish flushing all YouTube cookies, then cleanly close ONLY this profile
                    time.sleep(2.0)
                    _export_firefox_youtube_cookies(self.out_path, profile_dir=profile_dir)
                    _kill_only_profile_firefox(profile_dir)
                    self.finished_result.emit(
                        True,
                        f"Đăng nhập thành công! Đã lấy {count} cookie YouTube từ Profile riêng & tự tắt Firefox ({', '.join(auth[:3])})!",
                        str(self.out_path),
                    )
                    return
            except Exception:
                pass

        self.finished_result.emit(False, "Hết 5 phút chờ đăng nhập YouTube trên Firefox Profile riêng.", "")


class CapCutScanWorker(QThread):
    finished_scan = Signal(list)

    def run(self):
        try:
            res = scan_capcut_draft_folders()
        except Exception:
            res = []
        self.finished_scan.emit(res)


class AgyQuotaWorker(QThread):
    quota_ready = Signal(dict)

    def run(self):
        self.quota_ready.emit(AntigravityProcessor.get_quota_status(timeout=20))


class AgyAuthWorker(QThread):
    status_ready = Signal(bool, str)

    def __init__(self, mode: str = "check"):
        super().__init__()
        self.mode = mode  # "check" | "login" | "logout"

    def run(self):
        try:
            exe = AntigravityProcessor.ensure_installed()
            if self.mode == "login":
                proc = subprocess.Popen(
                    [exe, "--prompt-interactive", "Sign in to Google if requested, then reply READY."],
                    cwd=str(PROJECT_ROOT),
                    creationflags=0x00000010 if os.name == "nt" else 0,
                )
                proc.wait()
            elif self.mode == "logout":
                proc = subprocess.Popen(
                    [exe, "--prompt-interactive", "/logout"],
                    cwd=str(PROJECT_ROOT),
                    creationflags=0x00000010 if os.name == "nt" else 0,
                )
                proc.wait()

            # Verify session cleanly via `agy models` (exact formula from Video Summarizer Pro)
            res = subprocess.run(
                [exe, "models"],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
                creationflags=0x08000000 if os.name == "nt" else 0,
            )
            out = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
            ok = res.returncode == 0 and bool(out)
            self.status_ready.emit(ok, out[-600:])
        except Exception as exc:
            self.status_ready.emit(False, str(exc))


class VoicePreviewWorker(QThread):
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(self, voice_id: str, locale: str):
        super().__init__()
        self.voice_id = voice_id
        self.locale = locale

    def run(self):
        try:
            sample = (
                "Xin chào! Đây là giọng đọc CapCut của ReviewVideo Pro."
                if self.locale.lower().startswith("vi")
                else "Hey everyone! This is a CapCut voice preview from ReviewVideo Pro."
            )
            out_wav = Path(tempfile.gettempdir()) / "reviewvideo_capcut_preview.wav"
            ve = VoiceEngine(voice_id=self.voice_id, provider="capcut", rate=1.0)
            ve.synthesize_text(sample, out_wav)
            self.finished_ok.emit(str(out_wav))
        except Exception as exc:
            self.failed.emit(str(exc))


class PipelineWorker(QThread):
    log_msg = Signal(str, int)
    progress = Signal(int, str)
    job_done = Signal(dict)
    job_error = Signal(str)
    queue_finished = Signal(int, int)
    media_loaded = Signal(str)              # latest downloaded video path (always remembered for Frame Studio!)
    request_frame_edit = Signal(str, dict)  # video_path, current_frame_transform

    def __init__(self, jobs: list[dict[str, Any]], queue_obj: JobQueue | None = None):
        super().__init__()
        import threading

        self.jobs = jobs
        self.queue_obj = queue_obj
        self._stop = False
        self._frame_event = threading.Event()
        self._frame_result: dict[str, Any] | None = None

    def provide_frame_edit_result(self, ft: dict[str, Any] | None) -> None:
        self._frame_result = ft
        self._frame_event.set()

    def request_stop(self):
        from core import cancel_manager

        self._stop = True
        self._frame_event.set()
        cancel_manager.request_cancel()

    def run(self):
        from core import cancel_manager

        cancel_manager.reset_cancel()
        done_cnt = 0
        fail_cnt = 0
        total = max(1, len(self.jobs))
        for idx, job in enumerate(self.jobs, start=1):
            if self._stop:
                self.log_msg.emit("⏹ Đã dừng theo yêu cầu.", logging.WARNING)
                break
            src = job["source"]
            snap = job.get("config_snapshot") or {}
            jid = job.get("id", "")
            self.progress.emit(int(((idx - 1) / total) * 100), f"Đang xử lý ({idx}/{total}): {src[:52]}")
            if self.queue_obj and jid:
                self.queue_obj.update(jid, status="running")
            try:
                ck_mode = snap.get("cookie_mode", "off")
                if ck_mode == "firefox":
                    os.environ["YTDLP_COOKIES_FROM_BROWSER"] = "firefox"
                else:
                    os.environ.pop("YTDLP_COOKIES_FROM_BROWSER", None)

                live_cfg = load_config()
                ai_backend = str(live_cfg.get("ai_backend") or snap.get("ai_backend") or "agy").strip().lower()
                pipe = ReviewPipeline(ai_backend=ai_backend)
                pause_for_frame = bool(snap.get("pause_for_frame_edit", False))

                def _on_media_ready(media_obj: dict[str, Any], cur_ft: dict[str, Any] | None):
                    vpath = str(media_obj.get("proxy_video") or media_obj.get("source_video") or "")
                    if vpath:
                        self.media_loaded.emit(vpath)
                    if not pause_for_frame or self._stop:
                        return cur_ft
                    self.log_msg.emit("⏸️ Đã tải xong video — đang mở bảng Chỉnh Khung Hình trên video thật...", logging.INFO)
                    self._frame_event.clear()
                    self._frame_result = cur_ft
                    self.request_frame_edit.emit(vpath, dict(cur_ft or {}))
                    self._frame_event.wait()
                    self.log_msg.emit("▶️ Đã lưu khung hình mới — tiếp tục phân tích & xuất video!", logging.INFO)
                    return self._frame_result

                sources_list = list(job.get("sources")) if isinstance(job.get("sources"), list) else [src]
                auto_extra = int(snap.get("auto_channel_extra_count") or 0)
                if auto_extra > 0 and sources_list and str(sources_list[0]).strip().lower().startswith("http"):
                    from core.downloader_processor import DownloaderProcessor

                    self.log_msg.emit(
                        f"🎲 [Tự Gom Cùng Kênh] Giữ Link #1 làm Hook chính — đang tìm ngẫu nhiên thêm {auto_extra} video cùng kênh...",
                        logging.INFO,
                    )
                    extra_urls = DownloaderProcessor.fetch_random_channel_videos(
                        seed_url=str(sources_list[0]).strip(),
                        count=auto_extra,
                        exclude_urls=sources_list,
                        log_fn=lambda m: self.log_msg.emit(m, logging.INFO),
                    )
                    if extra_urls:
                        sources_list = sources_list + extra_urls
                    else:
                        self.log_msg.emit(
                            "⚠️ [Tự Gom Cùng Kênh] Không tìm thêm được video cùng kênh (kênh bị chặn/rỗng) — đang chạy với link gốc.",
                            logging.WARNING,
                        )

                common_kwargs = dict(
                    form_name="basic_preview_16x9",
                    voice_id=snap.get("voice_id") or "",
                    voice_provider="capcut",
                    voice_rate=1.0,
                    duration_percent=float(snap.get("duration_percent", 15)),
                    hook_placement=snap.get("hook_placement") or "start_and_middle",
                    country_locale=snap.get("country_locale") or "en-US",
                    auto_voice_by_ai=bool(snap.get("auto_voice_by_ai", True)),
                    unique_variant=True,
                    output_mode=snap.get("output_mode") or "render_form",
                    capcut_export_style="multi_track",
                    capcut_drafts_dir=snap.get("capcut_drafts_dir") or "",
                    final_speed=float(snap.get("final_speed", 1.0)),
                    final_volume_pct=float(snap.get("final_volume_pct", 100.0)),
                    frame_transform=snap.get("frame_transform") if pause_for_frame else None,
                    random_mirror=bool(snap.get("random_mirror", False)),
                    max_quality_ai=bool(live_cfg.get("max_quality_ai", snap.get("max_quality_ai", False))),
                    on_media_ready=_on_media_ready,
                )
                if len(sources_list) >= 2:
                    res = pipe.run_multi_source_full(sources=sources_list, **common_kwargs)
                else:
                    res = pipe.run_full(source=sources_list[0], **common_kwargs)
                done_cnt += 1
                if self.queue_obj and jid:
                    self.queue_obj.update(jid, status="done", output_path=res.get("output_mp4", ""))
                self.job_done.emit(res)
            except InterruptedError:
                if self.queue_obj and jid:
                    self.queue_obj.update(jid, status="pending", error="")
                self.log_msg.emit("⏹ Đã dừng ngay lập tức theo yêu cầu.", logging.WARNING)
                break
            except Exception as exc:
                fail_cnt += 1
                if self.queue_obj and jid:
                    self.queue_obj.update(jid, status="failed", error=str(exc))
                self.job_error.emit(f"Lỗi ({src}): {exc}")
            self.progress.emit(int((idx / total) * 100), f"Hoàn tất {idx}/{total}")
        self.queue_finished.emit(done_cnt, fail_cnt)


class CloudSyncWorker(QThread):
    finished_sync = Signal(dict)

    def __init__(self, mode: str = "pull", url: str = "", secret: str = "", owner: str = "", force_cookie: bool = False):
        super().__init__()
        self.mode = mode
        self.url = url
        self.secret = secret
        self.owner = owner
        self.force_cookie = force_cookie

    def run(self):
        from core import cloud_sync

        if self.mode == "upload_cookie":
            res = cloud_sync.upload_my_cookie(owner=self.owner)
        elif self.mode == "rotate_cookie":
            ok, msg = cloud_sync.mark_current_cookie_dead_and_rotate()
            res = {"ok": ok, "message": f"Đã đổi sang cookie của {msg}" if ok else msg, "error": "" if ok else msg}
        else:
            res = cloud_sync.pull_cloud_state(
                url=self.url,
                secret=self.secret,
                force_overwrite_cookie=self.force_cookie,
            )
        self.finished_sync.emit(res)


class UpdateCheckWorker(QThread):
    finished_check = Signal(bool, dict, str)

    def run(self):
        from core import update_manager

        try:
            manifest = update_manager.check_for_update()
            self.finished_check.emit(True, manifest, "")
        except Exception as exc:
            self.finished_check.emit(False, {}, str(exc))


class UpdateDownloadWorker(QThread):
    finished_download = Signal(bool, str, dict, str)

    def __init__(self, manifest: dict):
        super().__init__()
        self.manifest = manifest

    def run(self):
        from core import update_manager

        try:
            pkg = update_manager.download_update(self.manifest)
            self.finished_download.emit(True, str(pkg), self.manifest, "")
        except Exception as exc:
            self.finished_download.emit(False, "", self.manifest, str(exc))


class CliInstallWorker(QThread):
    finished_install = Signal(str, bool, str)

    def __init__(self, target: str):
        super().__init__()
        self.target = target

    def run(self):
        from review_engine.llm_client import LLMClient

        ok, msg = LLMClient.install_npm_cli(self.target)
        self.finished_install.emit(self.target, ok, msg)


class AiTestWorker(QThread):
    finished_test = Signal(str, bool, str)

    def __init__(self, target: str, keys: list[str]):
        super().__init__()
        self.target = target
        self.keys = keys

    def run(self):
        from review_engine.llm_client import LLMClient

        if self.target == "codex":
            ok, msg = LLMClient.test_codex_connection(override_keys=self.keys)
        else:
            ok, msg = LLMClient.test_claude_connection(override_keys=self.keys)
        self.finished_test.emit(self.target, ok, msg)


class ReviewVideoApp(QMainWindow):
    log_signal = Signal(str, int)

    def __init__(self):
        super().__init__()
        self.cfg = load_config()
        self.frame_transform = normalize_frame_transform(self.cfg.get("default_frame_transform"))
        self.last_sample_video: str = str(self.cfg.get("last_sample_video") or "")
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.queue = JobQueue(str(DATA_DIR / "gui_queue.json"))
        self.worker: PipelineWorker | None = None
        self.preview_worker: VoicePreviewWorker | None = None
        self.agy_worker: AgyAuthWorker | None = None
        self.quota_worker: AgyQuotaWorker | None = None
        self.ff_worker: FirefoxCookieWorker | None = None
        self.cc_scan_worker: CapCutScanWorker | None = None
        self.sync_worker: CloudSyncWorker | None = None
        self.upd_worker: UpdateCheckWorker | None = None
        self.cli_install_worker: CliInstallWorker | None = None
        self.ai_test_worker: AiTestWorker | None = None

        self.setWindowTitle("ReviewVideo Pro")
        icon_ico = PROJECT_ROOT / "assets" / "app_icon.ico"
        icon_png = PROJECT_ROOT / "assets" / "app_icon.png"
        if icon_ico.is_file():
            self.setWindowIcon(QIcon(str(icon_ico)))
        elif icon_png.is_file():
            self.setWindowIcon(QIcon(str(icon_png)))
        self.resize(1240, 760)
        self.setMinimumSize(1040, 650)
        chk_ico = (PROJECT_ROOT / "assets" / "check_white.png").resolve().as_posix()
        self.setStyleSheet(MODERN_QSS.replace("__CHECK_ICON_PATH__", chk_ico))

        self._build_ui()
        self._setup_logging()
        self._on_country_changed()
        self._refresh_cookie_status_label()
        self._refresh_queue_table()
        if AntigravityProcessor.executable():
            self._refresh_agy_quota()
        self._run_cloud_sync(mode="pull", silent=True)
        # Silent background GitHub Release check on startup (only notifies if a newer version exists!)
        QTimer.singleShot(2500, lambda: self._check_github_update(silent=True))

    def _setup_logging(self):
        self.log_signal.connect(self._append_log)
        handler = QtLogHandler(self.log_signal.emit)
        handler.setFormatter(logging.Formatter("%(asctime)s [%(name)s] %(message)s", "%H:%M:%S"))
        logging.getLogger().addHandler(handler)
        logging.getLogger().setLevel(logging.INFO)

    def _append_log(self, msg: str, level: int = logging.INFO):
        esc = html.escape(msg)
        if level >= logging.ERROR or "❌" in msg:
            color = "#f87171"
        elif level >= logging.WARNING or "⚠" in msg:
            color = "#fbbf24"
        elif "✅" in msg or "HOÀN TẤT" in msg:
            color = "#34d399"
        else:
            color = "#cbd5e1"
        self.log_view.append(f'<span style="color:{color};">{esc}</span>')

    # ------------------------------------------------------------------ SHELL + SIDEBAR
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        outer = QHBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Sidebar
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(196)
        sb = QVBoxLayout(sidebar)
        sb.setContentsMargins(12, 16, 12, 14)
        sb.setSpacing(6)

        brand = QLabel("ReviewVideo Pro")
        brand.setFont(QFont("Segoe UI", 14, QFont.Weight.Bold))
        brand.setStyleSheet("color: #f8fafc; padding: 2px 6px;")
        sub_brand = QLabel("Shot-First AI Studio")
        sub_brand.setStyleSheet("color: #64748b; font-size: 11.5px; padding: 0 6px 12px 6px;")
        sb.addWidget(brand)
        sb.addWidget(sub_brand)

        self.nav_grp = QButtonGroup(self)
        self.nav_grp.setExclusive(True)

        self.btn_nav_work = QPushButton("🎬  Chạy Video")
        self.btn_nav_work.setObjectName("NavBtn")
        self.btn_nav_work.setCheckable(True)
        self.btn_nav_work.setChecked(True)

        self.btn_nav_cfg = QPushButton("🎛️  Cấu Hình Video")
        self.btn_nav_cfg.setObjectName("NavBtn")
        self.btn_nav_cfg.setCheckable(True)

        self.btn_nav_set = QPushButton("⚙️  Cài Đặt")
        self.btn_nav_set.setObjectName("NavBtn")
        self.btn_nav_set.setCheckable(True)

        self.nav_grp.addButton(self.btn_nav_work, 0)
        self.nav_grp.addButton(self.btn_nav_cfg, 1)
        self.nav_grp.addButton(self.btn_nav_set, 2)
        sb.addWidget(self.btn_nav_work)
        sb.addWidget(self.btn_nav_cfg)
        sb.addWidget(self.btn_nav_set)
        sb.addStretch()

        # Status pills at bottom of sidebar
        hw = hardware_manager.get_hardware_profile()
        agy_ok = bool(AntigravityProcessor.executable())
        s_gpu = QLabel(f"● GPU: {hw.get('encoder', 'libx264')}")
        s_gpu.setStyleSheet("color: #60a5fa; font-size: 11.5px; padding: 2px 6px;")
        self.lbl_sb_agy = QLabel(f"● agy CLI: {'Sẵn sàng' if agy_ok else 'Chưa cài (tự cài)'}")
        self.lbl_sb_agy.setStyleSheet(f"color: {'#34d399' if agy_ok else '#f87171'}; font-size: 11.5px; padding: 2px 6px;")
        self.lbl_sb_quota = QLabel("⚡ Quota: đang kiểm tra...")
        self.lbl_sb_quota.setStyleSheet("color: #94a3b8; font-size: 11px; padding: 1px 6px 8px 6px;")
        sb.addWidget(s_gpu)
        sb.addWidget(self.lbl_sb_agy)
        sb.addWidget(self.lbl_sb_quota)

        from core import update_manager as _um

        self.btn_check_update = QPushButton(f"🔄  Cập nhật (v{_um.current_version()})")
        self.btn_check_update.clicked.connect(lambda: self._check_github_update(silent=False))
        sb.addWidget(self.btn_check_update)

        btn_out_dir = QPushButton("📁  Mở Output")
        btn_out_dir.clicked.connect(lambda: os.startfile(str(OUTPUT_DIR)) if OUTPUT_DIR.exists() else None)
        sb.addWidget(btn_out_dir)

        # Stacked Pages (1: Run & Log | 2: Video Config | 3: Settings)
        self.pages = QStackedWidget()
        self.pages.addWidget(self._build_work_page())
        self.pages.addWidget(self._build_video_config_page())
        self.pages.addWidget(self._build_settings_page())
        self.nav_grp.idClicked.connect(self.pages.setCurrentIndex)

        outer.addWidget(sidebar)
        outer.addWidget(self.pages, 1)

    # ------------------------------------------------------------------ PAGE 1: RUN & LOG ONLY
    def _build_work_page(self) -> QWidget:
        page = QWidget()
        lay = QHBoxLayout(page)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(14)

        # === LEFT (42%): LINK INPUT + QUEUE ===
        left_col = QVBoxLayout()
        left_col.setSpacing(12)

        link_card, l = _make_card()
        link_hdr = QHBoxLayout()
        link_hdr.addWidget(_lbl("Nạp Link YouTube", "SectionTitle"))
        link_hdr.addStretch()
        btn_local = QPushButton("+ File từ máy")
        btn_local.setObjectName("QuickPct")
        btn_local.clicked.connect(self._pick_local_files)
        link_hdr.addWidget(btn_local)
        l.addLayout(link_hdr)

        self.src_input = QPlainTextEdit()
        self.src_input.setPlaceholderText(
            "• Dán 1 link YouTube → làm 1 video review riêng\n"
            "• Dán từ 2 link trở lên (mỗi dòng 1 link) → tự động gộp tinh hoa tất cả thành 1 video tổng hợp!"
        )
        self.src_input.setFixedHeight(115)
        saved_links = str(self.cfg.get("last_input_links") or "")
        if saved_links:
            self.src_input.setPlainText(saved_links)
        self._links_save_timer = QTimer(self)
        self._links_save_timer.setSingleShot(True)
        self._links_save_timer.setInterval(400)
        self._links_save_timer.timeout.connect(self._persist_input_links)
        self.src_input.textChanged.connect(lambda: self._links_save_timer.start())
        l.addWidget(self.src_input)

        # Quick per-run controls right on Page 1: Thời lượng % & Tự gom thêm video cùng kênh
        q_pct_row = QHBoxLayout()
        q_pct_row.setSpacing(6)
        lbl_q_pct = _lbl("Thời lượng:")
        lbl_q_pct.setWordWrap(False)
        q_pct_row.addWidget(lbl_q_pct)
        self.spn_pct = QSpinBox()
        self.spn_pct.setRange(5, 85)
        self.spn_pct.setValue(int(self.cfg.get("default_duration_percent", 15)))
        self.spn_pct.setSuffix("%")
        self.spn_pct.setFixedWidth(82)
        self.spn_pct.valueChanged.connect(self._on_quick_run_param_changed)
        q_pct_row.addWidget(self.spn_pct)
        for pval in (15, 25, 40, 50):
            pb = QPushButton(f"{pval}%")
            pb.setObjectName("QuickPct")
            pb.clicked.connect(lambda _=False, v=pval: self.spn_pct.setValue(v))
            q_pct_row.addWidget(pb)
        q_pct_row.addStretch()
        l.addLayout(q_pct_row)

        q_ch_row = QHBoxLayout()
        q_ch_row.setSpacing(6)
        lbl_q_ch = _lbl("Gom cùng kênh:")
        lbl_q_ch.setWordWrap(False)
        q_ch_row.addWidget(lbl_q_ch)
        self.spn_auto_extra = QSpinBox()
        self.spn_auto_extra.setRange(0, 15)
        self.spn_auto_extra.setValue(int(self.cfg.get("default_auto_channel_extra_count", 0)))
        self.spn_auto_extra.setSpecialValueText("0 (Tắt)")
        self.spn_auto_extra.setPrefix("+")
        self.spn_auto_extra.setSuffix(" vid")
        self.spn_auto_extra.setFixedWidth(104)
        self.spn_auto_extra.setToolTip(
            "0 = Chỉ chạy đúng link dán ở trên.\n"
            "Điền > 0 = Giữ Link #1 làm Hook chính, tự vào đúng kênh YouTube/TikTok đó tìm ngẫu nhiên thêm N video khác rồi gộp chung!"
        )
        self.spn_auto_extra.valueChanged.connect(self._on_quick_run_param_changed)
        q_ch_row.addWidget(self.spn_auto_extra)
        for nval, nlbl in ((0, "Tắt"), (5, "+5"), (7, "+7"), (10, "+10")):
            nb = QPushButton(nlbl)
            nb.setObjectName("QuickPct")
            nb.clicked.connect(lambda _=False, v=nval: self.spn_auto_extra.setValue(v))
            q_ch_row.addWidget(nb)
        q_ch_row.addStretch()
        l.addLayout(q_ch_row)

        # Active config summary strip (updates live when user changes Page 1/2)
        self.lbl_active_cfg = _lbl("", "SubtleHint")
        self.lbl_active_cfg.setStyleSheet(
            "background:#0b0d12; border:1px solid #1f2433; border-radius:6px; padding:6px 10px; color:#93c5fd; font-size:12px;"
        )
        l.addWidget(self.lbl_active_cfg)

        act_row = QHBoxLayout()
        act_row.setSpacing(8)
        btn_run_now = QPushButton("▶  Bắt Đầu Chạy")
        btn_run_now.setObjectName("PrimaryBtn")
        btn_run_now.clicked.connect(self._run_immediate)
        btn_add_q = QPushButton("+ Vào Hàng Đợi")
        btn_add_q.clicked.connect(self._add_to_queue)
        btn_stop = QPushButton("■ Dừng")
        btn_stop.setObjectName("DangerBtn")
        btn_stop.setFixedWidth(82)
        btn_stop.clicked.connect(self._stop_worker)
        act_row.addWidget(btn_run_now, 2)
        act_row.addWidget(btn_add_q, 1)
        act_row.addWidget(btn_stop)
        l.addLayout(act_row)
        left_col.addWidget(link_card)

        # Queue Card
        q_card, ql = _make_card()
        qh = QHBoxLayout()
        qh.addWidget(_lbl("Hàng Đợi Tự Động", "SectionTitle"))
        qh.addStretch()
        btn_run_q = QPushButton("▶ Chạy tất cả")
        btn_run_q.setObjectName("SuccessBtn")
        btn_run_q.clicked.connect(self._run_queue)
        btn_retry_q = QPushButton("🔄 Chạy lại")
        btn_retry_q.setToolTip("Chạy lại các dòng đang chọn (hoặc tự chọn tất cả dòng bị lỗi failed nếu chưa chọn dòng nào)")
        btn_retry_q.clicked.connect(self._retry_queue_jobs)
        btn_del_q = QPushButton("Xóa chọn")
        btn_del_q.clicked.connect(self._remove_selected_queue)
        qh.addWidget(btn_run_q)
        qh.addWidget(btn_retry_q)
        qh.addWidget(btn_del_q)
        ql.addLayout(qh)

        self.q_table = QTableWidget(0, 3)
        self.q_table.setHorizontalHeaderLabels(["Trạng thái", "Cấu hình", "Nguồn"])
        self.q_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.q_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.q_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.q_table.verticalHeader().setVisible(False)
        self.q_table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.q_table.customContextMenuRequested.connect(self._on_queue_context_menu)
        self.q_table.cellDoubleClicked.connect(self._on_queue_double_clicked)
        ql.addWidget(self.q_table, 1)
        left_col.addWidget(q_card, 1)

        # === RIGHT (58%): FULL-HEIGHT LIVE LOG ===
        log_card, ll = _make_card()
        self.log_view = QTextEdit()
        self.log_view.setObjectName("LogView")
        self.log_view.setReadOnly(True)

        lh = QHBoxLayout()
        lh.addWidget(_lbl("Tiến Độ & Log Chi Tiết", "SectionTitle"))
        lh.addStretch()
        btn_copy_log = QPushButton("Copy Log")
        btn_copy_log.setObjectName("QuickPct")
        btn_copy_log.clicked.connect(lambda: QApplication.clipboard().setText(self.log_view.toPlainText()))
        btn_clr_log = QPushButton("Xóa Log")
        btn_clr_log.setObjectName("QuickPct")
        btn_clr_log.clicked.connect(self.log_view.clear)
        lh.addWidget(btn_copy_log)
        lh.addWidget(btn_clr_log)
        ll.addLayout(lh)

        self.lbl_status = _lbl("Sẵn sàng — dán link YouTube bên trái rồi bấm Bắt Đầu Chạy.", "SubtleHint")
        self.prog_bar = QProgressBar()
        self.prog_bar.setTextVisible(False)
        self.prog_bar.setValue(0)
        ll.addWidget(self.lbl_status)
        ll.addWidget(self.prog_bar)
        ll.addWidget(self.log_view, 1)

        lay.addLayout(left_col, 42)
        lay.addWidget(log_card, 58)
        return page

    # ------------------------------------------------------------------ PAGE 2: VIDEO CONFIG
    def _build_video_config_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(14)

        # Card 1: Market / Language (Duration % & Auto-Channel Fetch live directly on Page 1 for fast per-run tweaks)
        c1, l1 = _make_card()
        l1.addWidget(_lbl("Thị Trường & Ngôn Ngữ Đầu Ra", "SectionTitle"))
        self.cmb_country = QComboBox()
        for label, code in COUNTRIES:
            self.cmb_country.addItem(label, code)
        saved_loc = str(self.cfg.get("default_country_locale") or "en-US")
        idx_loc = self.cmb_country.findData(saved_loc)
        self.cmb_country.setCurrentIndex(idx_loc if idx_loc >= 0 else 0)
        self.cmb_country.currentIndexChanged.connect(self._on_country_changed)
        l1.addWidget(self.cmb_country)
        l1.addWidget(_lbl("Mẹo: Thời lượng (%) và Tự gom thêm video cùng kênh đã được đặt ngay tại trang Chạy Video để tiện đổi mỗi lần chạy.", "SubtleHint"))
        lay.addWidget(c1)

        # Card 2: CapCut Voice (AI Auto vs Manual)
        c2, l2 = _make_card()
        l2.addWidget(_lbl("Giọng Đọc CapCut", "SectionTitle"))
        self.chk_ai_voice = QCheckBox("AI tự chọn giọng CapCut hợp chủ đề && trend (tự lọc theo quốc gia)")
        self.chk_ai_voice.setChecked(bool(self.cfg.get("default_auto_voice", True)))
        self.chk_ai_voice.toggled.connect(self._toggle_manual_voice)
        l2.addWidget(self.chk_ai_voice)

        v_row = QHBoxLayout()
        self.cmb_voice = QComboBox()
        self.cmb_voice.setEnabled(not self.chk_ai_voice.isChecked())
        self.cmb_voice.currentIndexChanged.connect(self._refresh_active_cfg_summary)
        self.btn_preview = QPushButton("▶ Nghe thử")
        self.btn_preview.setEnabled(not self.chk_ai_voice.isChecked())
        self.btn_preview.setFixedWidth(106)
        self.btn_preview.clicked.connect(self._preview_voice)
        v_row.addWidget(self.cmb_voice, 1)
        v_row.addWidget(self.btn_preview)
        l2.addLayout(v_row)
        lay.addWidget(c2)

        # Card 3: Hook & Output Mode
        c3, l3 = _make_card()
        l3.addWidget(_lbl("Hook Âm Thanh Gốc & Chế Độ Xuất", "SectionTitle"))
        l3.addWidget(_lbl("Hook giọng gốc (tự tìm đoạn hay nhất & cắt tròn 1 câu hoàn chỉnh)"))
        hook_row = QHBoxLayout()
        hook_row.setSpacing(8)
        self.hook_grp = QButtonGroup(self)
        self.hook_grp.setExclusive(True)
        self._hook_values = ["none", "start_only", "middle_only", "start_and_middle"]
        self._hook_labels = ["Không dùng", "Chỉ đầu", "Chỉ giữa", "Đầu + Giữa"]
        saved_hook = str(self.cfg.get("default_hook_placement") or "start_and_middle")
        saved_h_idx = self._hook_values.index(saved_hook) if saved_hook in self._hook_values else 3
        for i, text in enumerate(self._hook_labels):
            b = QPushButton(text)
            b.setObjectName("PillBtn")
            b.setCheckable(True)
            if i == saved_h_idx:
                b.setChecked(True)
            self.hook_grp.addButton(b, i)
            hook_row.addWidget(b, 1)
        self.hook_grp.idClicked.connect(lambda _i: self._refresh_active_cfg_summary())
        l3.addLayout(hook_row)

        l3.addWidget(_lbl("Đầu ra video"))
        out_row = QHBoxLayout()
        out_row.setSpacing(8)
        self.out_grp = QButtonGroup(self)
        self.out_grp.setExclusive(True)
        b_mp4 = QPushButton("Xuất MP4 cơ bản")
        b_mp4.setObjectName("PillBtn")
        b_mp4.setCheckable(True)
        b_cc = QPushButton("Bắn sang CapCut PC")
        b_cc.setObjectName("PillBtn")
        b_cc.setCheckable(True)
        if str(self.cfg.get("default_output_mode") or "render_form") == "capcut_draft":
            b_cc.setChecked(True)
        else:
            b_mp4.setChecked(True)
        self.out_grp.addButton(b_mp4, 0)
        self.out_grp.addButton(b_cc, 1)
        self.out_grp.idClicked.connect(lambda _i: self._refresh_active_cfg_summary())
        out_row.addWidget(b_mp4, 1)
        out_row.addWidget(b_cc, 1)
        l3.addLayout(out_row)
        lay.addWidget(c3)

        # Card 4: Post-Render Speed & Volume (100% synced video + audio + subtitles)
        c4, l4 = _make_card()
        l4.addWidget(_lbl("Tốc Độ & Âm Lượng Thành Phẩm (chỉnh sau khi khớp hình + tiếng + sub)", "SectionTitle"))
        sv_row = QHBoxLayout()
        sv_row.setSpacing(16)

        spd_col = QVBoxLayout()
        spd_col.setSpacing(5)
        spd_col.addWidget(_lbl("Tốc độ video đầu ra (giữ khớp 100% hình, tiếng & sub)"))
        spd_r = QHBoxLayout()
        spd_r.setSpacing(6)
        self.spn_speed = QDoubleSpinBox()
        self.spn_speed.setRange(0.75, 2.00)
        self.spn_speed.setSingleStep(0.05)
        self.spn_speed.setDecimals(2)
        self.spn_speed.setSuffix("x")
        self.spn_speed.setValue(float(self.cfg.get("default_final_speed", 1.0)))
        self.spn_speed.setFixedWidth(98)
        self.spn_speed.valueChanged.connect(self._refresh_active_cfg_summary)
        spd_r.addWidget(self.spn_speed)
        for sval in (1.0, 1.15, 1.20, 1.30, 1.40):
            lbl_s = "1.0x" if sval == 1.0 else f"{sval:.2f}x"
            sb = QPushButton(lbl_s)
            sb.setObjectName("QuickPct")
            sb.clicked.connect(lambda _=False, v=sval: self.spn_speed.setValue(v))
            spd_r.addWidget(sb)
        spd_r.addStretch()
        spd_col.addLayout(spd_r)

        vol_col = QVBoxLayout()
        vol_col.setSpacing(5)
        vol_col.addWidget(_lbl("Âm lượng tổng đầu ra (có chống vỡ tiếng kiểu CapCut)"))
        vol_r = QHBoxLayout()
        vol_r.setSpacing(6)
        self.spn_vol = QSpinBox()
        self.spn_vol.setRange(20, 1000)
        self.spn_vol.setSingleStep(10)
        self.spn_vol.setSuffix("%")
        self.spn_vol.setValue(int(self.cfg.get("default_final_volume_pct", 100)))
        self.spn_vol.setFixedWidth(104)
        self.spn_vol.setToolTip("100% = 0 dB • 200% = +6 dB • 400% = +12 dB • 1000% = +20 dB (Max CapCut)")
        self.spn_vol.valueChanged.connect(self._refresh_active_cfg_summary)
        vol_r.addWidget(self.spn_vol)
        for vlabel, vval in (("100%", 100), ("+6dB", 200), ("+12dB", 400), ("Max 20dB", 1000)):
            vb = QPushButton(vlabel)
            vb.setObjectName("QuickPct")
            vb.clicked.connect(lambda _=False, v=vval: self.spn_vol.setValue(v))
            vol_r.addWidget(vb)
        vol_r.addStretch()
        vol_col.addLayout(vol_r)

        sv_row.addLayout(spd_col, 52)
        sv_row.addLayout(vol_col, 48)
        l4.addLayout(sv_row)

        # Frame & Position Studio (CapCut-style ratio + interactive drag/zoom) — single compact row
        fr_row = QHBoxLayout()
        fr_row.setSpacing(10)
        self.chk_pause_frame = QCheckBox("Chỉnh trên video tải về")
        self.chk_pause_frame.setToolTip(
            "Chỉ áp dụng chỉnh khung hình khi tích ô này (tải xong sẽ mở bảng Chỉnh Khung Hình trên video thật). "
            "Nếu bỏ tích, tool luôn giữ nguyên 100% khung hình gốc của video."
        )
        self.chk_pause_frame.setChecked(bool(self.cfg.get("default_pause_for_frame_edit", False)))
        self.chk_pause_frame.toggled.connect(self._refresh_active_cfg_summary)
        self.lbl_frame_summary = _lbl(f"Khung hình: {format_frame_summary(self.frame_transform)}", "SubtleHint")
        self.lbl_frame_summary.setStyleSheet(
            "background:#0b0d12; border:1px solid #1f2433; border-radius:6px; padding:6px 10px; color:#93c5fd; font-size:12px;"
        )
        btn_edit_frame = QPushButton("🖼️ Chỉnh Khung Hình (Kiểu CapCut)")
        btn_edit_frame.setObjectName("PrimaryBtn")
        btn_edit_frame.clicked.connect(self._open_frame_studio)
        fr_row.addWidget(self.chk_pause_frame)
        fr_row.addWidget(self.lbl_frame_summary, 1)
        fr_row.addWidget(btn_edit_frame)
        l4.addLayout(fr_row)

        self.chk_random_mirror = QCheckBox("Random lật gương (~50% theo từng câu — lách bản quyền, tắt nếu video gốc có nhiều chữ)")
        self.chk_random_mirror.setChecked(bool(self.cfg.get("default_random_mirror", False)))
        self.chk_random_mirror.toggled.connect(self._refresh_active_cfg_summary)
        l4.addWidget(self.chk_random_mirror)

        self.chk_max_quality_ai = QCheckBox("Chất lượng AI Tối Đa (Max Quality — lưới 4×4 Full HD, tư duy sâu + kiểm duyệt chuốt lời Pass 3B)")
        self.chk_max_quality_ai.setChecked(bool(self.cfg.get("max_quality_ai", False)))
        self.chk_max_quality_ai.toggled.connect(self._refresh_active_cfg_summary)
        l4.addWidget(self.chk_max_quality_ai)
        lay.addWidget(c4)

        # Save Video Config as Default
        s_row = QHBoxLayout()
        btn_save_vcfg = QPushButton("💾  Lưu Cấu Hình Video Mặc Định")
        btn_save_vcfg.setObjectName("SuccessBtn")
        btn_save_vcfg.setFixedWidth(250)
        btn_save_vcfg.clicked.connect(self._save_video_config)
        s_row.addWidget(btn_save_vcfg)
        s_row.addStretch()
        lay.addLayout(s_row)
        lay.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        scroll.setWidget(page)
        return scroll

    # ------------------------------------------------------------------ PAGE 2: CLEAN SETTINGS
    def _build_settings_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(14)

        # Card 1: AI Brain Selector — Antigravity/Gemini CLI (Hydrogen) OR Codex CLI (ChatGPT gpt-6.1-sol)
        c1, l1 = _make_card()
        l1.addWidget(_lbl("Bộ Não AI (Chọn 1 trong 2)", "SectionTitle"))

        ai_row = QHBoxLayout()
        ai_row.setSpacing(8)
        self.ai_grp = QButtonGroup(self)
        self.ai_grp.setExclusive(True)
        b_agy = QPushButton("⚡ Gemini CLI (AGY)")
        b_agy.setObjectName("PillBtn")
        b_agy.setCheckable(True)
        b_codex = QPushButton("🧠 Codex CLI (ChatGPT — gpt-6.1-sol)")
        b_codex.setObjectName("PillBtn")
        b_codex.setCheckable(True)
        cur_backend = str(self.cfg.get("ai_backend") or "agy").strip().lower()
        if cur_backend == "codex":
            b_codex.setChecked(True)
        else:
            b_agy.setChecked(True)
        self.ai_grp.addButton(b_agy, 0)
        self.ai_grp.addButton(b_codex, 1)
        ai_row.addWidget(b_agy, 1)
        ai_row.addWidget(b_codex, 1)
        l1.addLayout(ai_row)

        # Panel A: Antigravity CLI
        self.agy_panel = QWidget()
        agy_v = QVBoxLayout(self.agy_panel)
        agy_v.setContentsMargins(0, 6, 0, 0)
        agy_v.setSpacing(8)
        exe_path = AntigravityProcessor.executable() or "Chưa cài (bấm Đăng nhập Google sẽ tự tải & cài từ Google)"
        self.lbl_agy_status = _lbl(f"CLI: {exe_path}", "SubtleHint")
        agy_v.addWidget(self.lbl_agy_status)
        self.lbl_agy_quota = _lbl("⚡ Quota Gemini còn lại: đang kiểm tra...", "SubtleHint")
        self.lbl_agy_quota.setStyleSheet(
            "background:#0b0d12; border:1px solid #1f2433; border-radius:6px; padding:6px 10px; color:#93c5fd; font-size:12px;"
        )
        agy_v.addWidget(self.lbl_agy_quota)
        agy_row = QHBoxLayout()
        self.btn_agy_login = QPushButton("🔐 Đăng nhập Google")
        self.btn_agy_login.setObjectName("PrimaryBtn")
        self.btn_agy_login.clicked.connect(lambda: self._run_agy_auth("login"))
        self.btn_agy_logout = QPushButton("🔄 Đổi tài khoản")
        self.btn_agy_logout.clicked.connect(lambda: self._run_agy_auth("logout"))
        self.btn_agy_check = QPushButton("🔎 Kiểm tra kết nối")
        self.btn_agy_check.clicked.connect(lambda: self._run_agy_auth("check"))
        self.btn_agy_quota = QPushButton("📊 Xem Quota %")
        self.btn_agy_quota.clicked.connect(self._refresh_agy_quota)
        agy_row.addWidget(self.btn_agy_login)
        agy_row.addWidget(self.btn_agy_logout)
        agy_row.addWidget(self.btn_agy_check)
        agy_row.addWidget(self.btn_agy_quota)
        agy_row.addStretch()
        agy_v.addLayout(agy_row)
        l1.addWidget(self.agy_panel)

        # Panel B: Codex CLI (keys auto-synced from Google Sheet — zero exposed raw keys on UI!)
        from review_engine.llm_client import LLMClient as _LLMCheck

        self.codex_panel = QWidget()
        cdx_v = QVBoxLayout(self.codex_panel)
        cdx_v.setContentsMargins(0, 6, 0, 0)
        cdx_v.setSpacing(8)
        codex_exe = _LLMCheck.find_codex_executable() or "Chưa tìm thấy codex.cmd"
        saved_k_cnt = len([k for k in (self.cfg.get("codex_api_keys") or []) if str(k).strip()])
        self.lbl_codex_status = _lbl(
            f"CLI: {codex_exe}  •  Cloud Keys: {saved_k_cnt} key sẵn sàng",
            "SubtleHint",
        )
        cdx_v.addWidget(self.lbl_codex_status)

        srv_row = QHBoxLayout()
        srv_row.setSpacing(8)
        srv_row.addWidget(_lbl("Server API:"))
        self.cmb_codex_provider = QComboBox()
        self.cmb_codex_provider.addItem("XingchiAPI (gpt-6.1-sol)", "xingchi")
        self.cmb_codex_provider.addItem("AgentRouter (agentrouter.org — gpt-6.2-sol)", "agentrouter")
        cur_prov = str(self.cfg.get("codex_provider") or "xingchi").strip().lower()
        self.cmb_codex_provider.setCurrentIndex(1 if cur_prov == "agentrouter" else 0)
        self.cmb_codex_provider.currentIndexChanged.connect(self._on_codex_provider_changed)
        srv_row.addWidget(self.cmb_codex_provider)
        srv_row.addStretch()
        cdx_v.addLayout(srv_row)

        # AgentRouter quick config panel (Base URL, Model, Multi-Key box — shown only when AgentRouter is selected)
        self.ar_box = QWidget()
        ar_v = QVBoxLayout(self.ar_box)
        ar_v.setContentsMargins(0, 4, 0, 4)
        ar_v.setSpacing(6)
        ar_top = QHBoxLayout()
        ar_top.setSpacing(6)
        ar_top.addWidget(_lbl("Base URL:"))
        self.edt_ar_url = QLineEdit(str(self.cfg.get("agentrouter_base_url") or "https://agentrouter.org/v1"))
        self.edt_ar_url.setMinimumWidth(210)
        ar_top.addWidget(self.edt_ar_url, 2)
        ar_top.addWidget(_lbl("Model:"))
        self.edt_ar_model = QLineEdit(str(self.cfg.get("agentrouter_model") or "gpt-6.2-sol"))
        self.edt_ar_model.setFixedWidth(130)
        ar_top.addWidget(self.edt_ar_model, 1)
        ar_v.addLayout(ar_top)

        ar_v.addWidget(_lbl("API Keys AgentRouter (mỗi dòng 1 key — tự xoay vòng khi hết/lỗi):", "SubtleHint"))
        self.edt_ar_keys = QPlainTextEdit()
        self.edt_ar_keys.setFixedHeight(64)
        self.edt_ar_keys.setPlaceholderText("Dán 1 hoặc nhiều key sk-... (mỗi dòng 1 key)")
        existing_ar = list(self.cfg.get("agentrouter_api_keys") or [])
        s_ar = str(self.cfg.get("agentrouter_api_key") or "").strip()
        if s_ar and s_ar not in existing_ar:
            existing_ar.insert(0, s_ar)
        self.edt_ar_keys.setPlainText("\n".join(existing_ar))
        ar_v.addWidget(self.edt_ar_keys)

        ar_btn_row = QHBoxLayout()
        btn_save_ar = QPushButton("💾 Lưu API AgentRouter")
        btn_save_ar.setObjectName("PrimaryBtn")
        btn_save_ar.clicked.connect(self._save_agentrouter_settings)
        ar_btn_row.addWidget(btn_save_ar)
        ar_btn_row.addStretch()
        ar_v.addLayout(ar_btn_row)
        self.ar_box.setVisible(cur_prov == "agentrouter")
        cdx_v.addWidget(self.ar_box)

        cdx_row = QHBoxLayout()
        self.btn_test_codex = QPushButton("🧪 Kiểm tra Codex CLI")
        self.btn_test_codex.setObjectName("PrimaryBtn")
        self.btn_test_codex.clicked.connect(self._test_codex_cli)
        self.btn_install_codex = QPushButton("⬇ Tự cài Codex CLI")
        self.btn_install_codex.clicked.connect(lambda: self._install_cli_auto("codex"))
        btn_sync_now = QPushButton("🔄 Đồng bộ Cloud ngay")
        btn_sync_now.clicked.connect(lambda: self._run_cloud_sync(mode="pull", silent=False, force_cookie=False))
        cdx_row.addWidget(self.btn_test_codex)
        cdx_row.addWidget(self.btn_install_codex)
        cdx_row.addWidget(btn_sync_now)
        cdx_row.addStretch()
        cdx_v.addLayout(cdx_row)
        l1.addWidget(self.codex_panel)

        self.ai_grp.idClicked.connect(self._on_ai_backend_toggled)
        self._on_ai_backend_toggled(1 if cur_backend == "codex" else 0, save_now=False)
        lay.addWidget(c1)

        # Card 2: Shared YouTube Cookie (Firefox Dedicated Profile + Auto Cloud Sync)
        from core import cloud_sync as _cs

        _sync_url, _sync_sec, sync_owner = _cs.get_sync_settings(self.cfg)
        c2, l2 = _make_card()
        ck_hdr = QHBoxLayout()
        ck_hdr.addWidget(_lbl("Cookie YouTube Dùng Chung (Tự Đồng Bộ Cloud)", "SectionTitle"))
        ck_hdr.addStretch()
        ck_hdr.addWidget(_lbl("Tên máy:"))
        self.edt_sync_owner = QLineEdit(sync_owner)
        self.edt_sync_owner.setFixedWidth(160)
        ck_hdr.addWidget(self.edt_sync_owner)
        l2.addLayout(ck_hdr)

        self.lbl_ff_status = _lbl("", "SubtleHint")
        l2.addWidget(self.lbl_ff_status)

        ff_lay = QHBoxLayout()
        self.btn_grab_ff = QPushButton("🦊 Lấy Cookie mới (tự đẩy Cloud)")
        self.btn_grab_ff.setObjectName("PrimaryBtn")
        self.btn_grab_ff.clicked.connect(lambda: self._run_firefox_cookie_grab(reset_profile=True))
        self.btn_sync_rot_ck = QPushButton("♻️ Đổi Cookie khác")
        self.btn_sync_rot_ck.setToolTip("Đánh dấu cookie hiện tại đã chết trên Cloud và lấy cookie sống của máy khác.")
        self.btn_sync_rot_ck.clicked.connect(lambda: self._run_cloud_sync(mode="rotate_cookie", silent=False))
        btn_test_ff = QPushButton("🧪 Test Cookie")
        btn_test_ff.clicked.connect(self._test_firefox_cookie)
        btn_del_ff = QPushButton("🗑 Xóa")
        btn_del_ff.clicked.connect(self._clear_firefox_cookie)
        ff_lay.addWidget(self.btn_grab_ff)
        ff_lay.addWidget(self.btn_sync_rot_ck)
        ff_lay.addWidget(btn_test_ff)
        ff_lay.addWidget(btn_del_ff)
        ff_lay.addStretch()
        l2.addLayout(ff_lay)
        lay.addWidget(c2)

        # Card 3: CapCut PC Drafts Folder (with PC-wide scanner!)
        c3, l3 = _make_card()
        l3.addWidget(_lbl("Thư Mục Dự Án CapCut PC (khi chọn Bắn sang CapCut)", "SectionTitle"))
        cc_row = QHBoxLayout()
        self.edt_cc_dir = QLineEdit(str(self.cfg.get("capcut_drafts_dir") or default_capcut_drafts_dir()))
        self.btn_cc_scan = QPushButton("🔍 Quét toàn PC")
        self.btn_cc_scan.setObjectName("PrimaryBtn")
        self.btn_cc_scan.clicked.connect(self._scan_capcut_folders)
        btn_cc_browse = QPushButton("📂 Chọn...")
        btn_cc_browse.clicked.connect(self._pick_capcut_dir)
        btn_cc_open = QPushButton("Mở")
        btn_cc_open.clicked.connect(self._open_capcut_dir)
        cc_row.addWidget(self.edt_cc_dir, 1)
        cc_row.addWidget(self.btn_cc_scan)
        cc_row.addWidget(btn_cc_browse)
        cc_row.addWidget(btn_cc_open)
        l3.addLayout(cc_row)
        self.lbl_cc_status = _lbl("Bấm 'Quét toàn PC' để tự tìm thư mục chứa project CapCut trên mọi ổ đĩa.", "SubtleHint")
        l3.addWidget(self.lbl_cc_status)
        lay.addWidget(c3)

        # Card 4: Disk Cleanup (temp/ + output/ + completed queue items)
        c4, l4 = _make_card()
        l4.addWidget(_lbl("🧹 Dọn Dẹp Bộ Nhớ & Video Cũ (Giải Phóng Ổ Đĩa)", "SectionTitle"))
        self.lbl_disk_usage = _lbl("Đang tính dung lượng temp/ và output/...", "SubtleHint")
        l4.addWidget(self.lbl_disk_usage)
        cln_row = QHBoxLayout()
        btn_scan_disk = QPushButton("🔄 Quét dung lượng")
        btn_scan_disk.clicked.connect(self._refresh_disk_usage)
        btn_clean_temp = QPushButton("🧹 Xóa file tạm (temp/)")
        btn_clean_temp.clicked.connect(lambda: self._cleanup_storage("temp"))
        btn_clean_output = QPushButton("🗑 Xóa video đã xuất (output/)")
        btn_clean_output.clicked.connect(lambda: self._cleanup_storage("output"))
        btn_clean_all = QPushButton("💥 Dọn SẠCH TẤT CẢ (temp + output + lịch sử đã xong)")
        btn_clean_all.setObjectName("DangerBtn")
        btn_clean_all.clicked.connect(lambda: self._cleanup_storage("all"))
        cln_row.addWidget(btn_scan_disk)
        cln_row.addWidget(btn_clean_temp)
        cln_row.addWidget(btn_clean_output)
        cln_row.addWidget(btn_clean_all)
        cln_row.addStretch()
        l4.addLayout(cln_row)
        lay.addWidget(c4)
        QTimer.singleShot(800, self._refresh_disk_usage)

        # Save Button
        save_row = QHBoxLayout()
        btn_save = QPushButton("💾  Lưu Cài Đặt")
        btn_save.setObjectName("SuccessBtn")
        btn_save.setFixedWidth(180)
        btn_save.clicked.connect(self._save_settings)
        save_row.addWidget(btn_save)
        save_row.addStretch()
        lay.addLayout(save_row)
        lay.addStretch()
        return page

    # ------------------------------------------------------------------ INTERACTION LOGIC
    @staticmethod
    def _dir_size_bytes(folder: Path) -> int:
        total = 0
        if not folder.is_dir():
            return 0
        for p in folder.rglob("*"):
            try:
                if p.is_file():
                    total += p.stat().st_size
            except Exception:
                pass
        return total

    @staticmethod
    def _fmt_size(n_bytes: int) -> str:
        if n_bytes >= 1024 ** 3:
            return f"{n_bytes / (1024 ** 3):.2f} GB"
        return f"{n_bytes / (1024 ** 2):.1f} MB"

    def _refresh_disk_usage(self):
        try:
            temp_sz = self._dir_size_bytes(PROJECT_ROOT / "temp")
            out_sz = self._dir_size_bytes(PROJECT_ROOT / "output")
            tot_sz = temp_sz + out_sz
            self.lbl_disk_usage.setText(
                f"📊 Hiện đang chiếm ổ đĩa:  temp/ = {self._fmt_size(temp_sz)}   |   "
                f"output/ = {self._fmt_size(out_sz)}   |   Tổng = {self._fmt_size(tot_sz)}"
            )
        except Exception as exc:
            self.lbl_disk_usage.setText(f"Không quét được dung lượng: {exc}")

    def _cleanup_storage(self, scope: str):
        if self.worker and self.worker.isRunning():
            QMessageBox.warning(
                self,
                "Đang có tiến trình chạy",
                "Vui lòng bấm ⏹ Dừng hoặc chờ video đang chạy xong trước khi dọn file!",
            )
            return

        temp_dir = PROJECT_ROOT / "temp"
        out_dir = PROJECT_ROOT / "output"
        temp_sz = self._dir_size_bytes(temp_dir)
        out_sz = self._dir_size_bytes(out_dir)

        if scope == "temp":
            msg = f"Xóa toàn bộ file tạm trong temp/ ({self._fmt_size(temp_sz)})?\n(Video tải tạm, proxy, ảnh lưới, cache chạy cũ — KHÔNG ảnh hưởng config hay API key.)"
        elif scope == "output":
            msg = f"Xóa toàn bộ video đã xuất cũ trong output/ ({self._fmt_size(out_sz)})?\n(Dự án đã bắn sang CapCut PC vẫn giữ nguyên.)"
        else:
            msg = (
                f"Dọn SẠCH TẤT CẢ file tạm + video xuất cũ ({self._fmt_size(temp_sz + out_sz)}) "
                f"và xóa các mục đã hoàn tất/lỗi trong Hàng đợi?\n"
                "(Giữ nguyên config.json, API key, Form, dự án CapCut PC và các job đang chờ chạy.)"
            )

        if QMessageBox.question(self, "Xác nhận dọn dẹp", msg, QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
            return

        import shutil as _shutil

        targets: list[Path] = []
        if scope in ("temp", "all"):
            targets.append(temp_dir)
        if scope in ("output", "all"):
            targets.append(out_dir)

        removed = 0
        failed = 0
        for tdir in targets:
            if not tdir.is_dir():
                continue
            for child in list(tdir.iterdir()):
                try:
                    if child.is_dir():
                        _shutil.rmtree(child, ignore_errors=False)
                    else:
                        child.unlink(missing_ok=True)
                    removed += 1
                except Exception:
                    failed += 1

        if scope == "all":
            try:
                for j in self.queue.snapshot():
                    st = str(j.get("status") or "").lower()
                    if st in ("done", "failed", "cancelled"):
                        self.queue.remove(str(j.get("id")))
                self._refresh_queue_table()
            except Exception:
                pass

        self._refresh_disk_usage()
        self._append_log(f"🧹 Đã dọn dẹp ({scope}): xóa {removed} mục" + (f", bỏ qua {failed} file đang mở" if failed else "") + ".", logging.INFO)
        QMessageBox.information(
            self,
            "Dọn dẹp hoàn tất",
            f"Đã xóa {removed} mục cũ!" + (f"\n(Có {failed} file đang được ứng dụng khác mở nên được bỏ qua.)" if failed else ""),
        )

    def _on_country_changed(self):
        loc = self.cmb_country.currentData() or "en-US"
        voices = list_capcut_voices(locale=loc)
        saved_vid = str(self.cfg.get("default_voice_id") or "").strip()
        self.cmb_voice.blockSignals(True)
        self.cmb_voice.clear()
        match_idx = 0
        for i, v in enumerate(voices):
            self.cmb_voice.addItem(f"{v['name']}  ({v['id']})", v["id"])
            if saved_vid and v["id"] == saved_vid:
                match_idx = i
        if not voices:
            self.cmb_voice.addItem("(Không có giọng CapCut)", "")
        else:
            self.cmb_voice.setCurrentIndex(match_idx)
        self.cmb_voice.blockSignals(False)
        self._refresh_active_cfg_summary()

    def _toggle_manual_voice(self, ai_checked: bool):
        self.cmb_voice.setEnabled(not ai_checked)
        self.btn_preview.setEnabled(not ai_checked)
        self._refresh_active_cfg_summary()

    def _resolve_latest_sample_video(self) -> str:
        if self.last_sample_video and os.path.isfile(self.last_sample_video):
            return self.last_sample_video
        temp_dir = PROJECT_ROOT / "temp"
        if temp_dir.is_dir():
            cands = sorted(
                list(temp_dir.rglob("source_video_low.mp4")) + list(temp_dir.rglob("source_video.mp4")),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if cands:
                return str(cands[0])
        return ""

    def _on_worker_media_loaded(self, video_path: str):
        if video_path and os.path.isfile(video_path):
            self.last_sample_video = video_path
            self.cfg["last_sample_video"] = video_path
            save_config(self.cfg)

    def _open_frame_studio(self):
        dlg = FrameStudioDialog(
            self.frame_transform,
            self,
            sample_video_path=self._resolve_latest_sample_video(),
        )
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.frame_transform = dlg.result_transform()
            self.cfg["default_frame_transform"] = self.frame_transform
            save_config(self.cfg)
            self.lbl_frame_summary.setText(f"Khung hình: {format_frame_summary(self.frame_transform)}")
            self._refresh_active_cfg_summary()

    def _refresh_active_cfg_summary(self):
        if not hasattr(self, "lbl_active_cfg") or not hasattr(self, "hook_grp") or not hasattr(self, "spn_speed"):
            return
        loc = self.cmb_country.currentData() or "en-US"
        pct = self.spn_pct.value()
        v_txt = "AI Tự Chọn Giọng" if self.chk_ai_voice.isChecked() else (self.cmb_voice.currentText().split("  (")[0] or "Thủ công")
        h_idx = max(0, self.hook_grp.checkedId())
        h_txt = self._hook_labels[h_idx] if h_idx < len(self._hook_labels) else "Đầu + Giữa"
        o_txt = "CapCut PC" if self.out_grp.checkedId() == 1 else "MP4"
        spd = self.spn_speed.value()
        vol = self.spn_vol.value()
        use_custom_frame = hasattr(self, "chk_pause_frame") and self.chk_pause_frame.isChecked()
        fr = self.frame_transform.get("ratio", "16:9") if use_custom_frame else "Khung Gốc"
        cur_be = self._current_ai_backend()
        ai_lbl = "Codex CLI (gpt-6.1-sol)" if cur_be == "codex" else "AGY Hydrogen"
        if hasattr(self, "lbl_frame_summary"):
            if use_custom_frame:
                self.lbl_frame_summary.setText(f"Khung hình: {format_frame_summary(self.frame_transform)}")
            else:
                self.lbl_frame_summary.setText("Khung hình: Giữ nguyên khung gốc của video (tích ô bên trái để chỉnh)")
        extra_n = self.spn_auto_extra.value() if hasattr(self, "spn_auto_extra") else 0
        extra_txt = f"  •  +{extra_n} cùng kênh" if extra_n > 0 else ""
        mir_txt = "  •  Lật gương" if (hasattr(self, "chk_random_mirror") and self.chk_random_mirror.isChecked()) else ""
        mq_txt = "  •  Max AI" if (hasattr(self, "chk_max_quality_ai") and self.chk_max_quality_ai.isChecked()) else ""
        self.lbl_active_cfg.setText(
            f"Cấu hình:  {ai_lbl}{mq_txt}  •  {loc}  •  {pct}%{extra_txt}  •  {fr}{mir_txt}  •  {v_txt}  •  Hook: {h_txt}  •  {spd:.2f}x / {vol}%  •  {o_txt}"
        )

    def _on_quick_run_param_changed(self):
        try:
            self.cfg = load_config()
            if hasattr(self, "spn_pct"):
                self.cfg["default_duration_percent"] = int(self.spn_pct.value())
            if hasattr(self, "spn_auto_extra"):
                self.cfg["default_auto_channel_extra_count"] = int(self.spn_auto_extra.value())
            save_config(self.cfg)
        except Exception:
            pass
        if hasattr(self, "cmb_country"):
            self._refresh_active_cfg_summary()

    def _save_video_config(self, silent: bool = False):
        self.cfg = load_config()
        h_idx = max(0, self.hook_grp.checkedId())
        self.cfg["ai_backend"] = self._current_ai_backend()
        self.cfg["default_country_locale"] = self.cmb_country.currentData() or "en-US"
        self.cfg["default_duration_percent"] = int(self.spn_pct.value())
        self.cfg["default_auto_channel_extra_count"] = int(self.spn_auto_extra.value())
        self.cfg["default_auto_voice"] = self.chk_ai_voice.isChecked()
        self.cfg["default_voice_id"] = str(self.cmb_voice.currentData() or "").strip()
        self.cfg["default_hook_placement"] = self._hook_values[h_idx]
        self.cfg["default_output_mode"] = "capcut_draft" if self.out_grp.checkedId() == 1 else "render_form"
        self.cfg["default_final_speed"] = round(float(self.spn_speed.value()), 2)
        self.cfg["default_final_volume_pct"] = int(self.spn_vol.value())
        self.cfg["default_frame_transform"] = self.frame_transform
        self.cfg["default_pause_for_frame_edit"] = self.chk_pause_frame.isChecked()
        self.cfg["default_random_mirror"] = self.chk_random_mirror.isChecked() if hasattr(self, "chk_random_mirror") else False
        self.cfg["max_quality_ai"] = self.chk_max_quality_ai.isChecked() if hasattr(self, "chk_max_quality_ai") else False
        save_config(self.cfg)
        self._refresh_active_cfg_summary()
        if not silent:
            QMessageBox.information(self, "Đã lưu", "✅ Đã lưu cấu hình video, giọng đọc & khung hình mặc định.")

    def closeEvent(self, event):
        try:
            self._persist_input_links()
            self._save_video_config(silent=True)
        except Exception:
            pass
        super().closeEvent(event)

    def _refresh_cookie_status_label(self):
        ff_ok = bool(_find_firefox_exe())
        ck_ok = (DATA_DIR / "youtube_cookies.txt").is_file()
        if ck_ok:
            self.lbl_ff_status.setText("🟢 Đã lưu Cookie YouTube từ Firefox Profile riêng (sẵn sàng tải 1080p).")
            self.lbl_ff_status.setStyleSheet("color: #34d399; font-size: 12px; font-weight: 600;")
        elif ff_ok:
            self.lbl_ff_status.setText("🟡 Chưa có Cookie — bấm 'Đăng nhập YouTube (Profile mới)' để lấy Cookie bền lâu.")
            self.lbl_ff_status.setStyleSheet("color: #fbbf24; font-size: 12px;")
        else:
            self.lbl_ff_status.setText("⚪ Máy chưa cài Firefox — bấm 'Đăng nhập YouTube (Profile mới)' tool sẽ tự cài Firefox.")
            self.lbl_ff_status.setStyleSheet("color: #94a3b8; font-size: 12px;")

    def _current_cookie_mode(self) -> str:
        return "firefox" if (DATA_DIR / "youtube_cookies.txt").is_file() else "off"

    def _preview_voice(self):
        vid = self.cmb_voice.currentData()
        if not vid:
            return
        loc = self.cmb_country.currentData() or "en-US"
        self.btn_preview.setEnabled(False)
        self.btn_preview.setText("⏳...")
        self.preview_worker = VoicePreviewWorker(vid, loc)
        self.preview_worker.finished_ok.connect(self._on_preview_ok)
        self.preview_worker.failed.connect(self._on_preview_err)
        self.preview_worker.start()

    def _on_preview_ok(self, wav_path: str):
        self.btn_preview.setEnabled(not self.chk_ai_voice.isChecked())
        self.btn_preview.setText("▶ Nghe thử")
        try:
            import winsound
            winsound.PlaySound(wav_path, winsound.SND_FILENAME | winsound.SND_ASYNC)
        except Exception:
            os.startfile(wav_path)

    def _on_preview_err(self, err: str):
        self.btn_preview.setEnabled(not self.chk_ai_voice.isChecked())
        self.btn_preview.setText("▶ Nghe thử")
        QMessageBox.warning(self, "Lỗi nghe thử giọng", err)

    def _pick_local_files(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Chọn video local", "", "Video (*.mp4 *.mkv *.mov *.avi *.webm);;All (*.*)"
        )
        if files:
            cur = self.src_input.toPlainText().strip()
            self.src_input.setPlainText("\n".join(([cur] if cur else []) + files))

    def _collect_snapshot(self) -> dict[str, Any]:
        for spn_name in ("spn_pct", "spn_auto_extra", "spn_speed", "spn_vol"):
            spn = getattr(self, spn_name, None)
            if spn is not None:
                try:
                    spn.interpretText()
                except Exception:
                    pass
        h_idx = max(0, self.hook_grp.checkedId())
        return {
            "ai_backend": self._current_ai_backend(),
            "country_locale": self.cmb_country.currentData() or "en-US",
            "auto_voice_by_ai": self.chk_ai_voice.isChecked(),
            "voice_id": "" if self.chk_ai_voice.isChecked() else (self.cmb_voice.currentData() or ""),
            "hook_placement": self._hook_values[h_idx],
            "duration_percent": int(self.spn_pct.value()),
            "auto_channel_extra_count": int(self.spn_auto_extra.value()) if hasattr(self, "spn_auto_extra") else 0,
            "final_speed": round(float(self.spn_speed.value()), 2),
            "final_volume_pct": int(self.spn_vol.value()),
            "frame_transform": dict(self.frame_transform),
            "pause_for_frame_edit": self.chk_pause_frame.isChecked(),
            "random_mirror": self.chk_random_mirror.isChecked() if hasattr(self, "chk_random_mirror") else False,
            "max_quality_ai": self.chk_max_quality_ai.isChecked() if hasattr(self, "chk_max_quality_ai") else False,
            "output_mode": "capcut_draft" if self.out_grp.checkedId() == 1 else "render_form",
            "capcut_drafts_dir": self.edt_cc_dir.text().strip(),
            "cookie_mode": self._current_cookie_mode(),
        }

    def _add_to_queue(self):
        lines = [ln.strip() for ln in self.src_input.toPlainText().splitlines() if ln.strip()]
        if not lines:
            QMessageBox.information(self, "Thiếu link", "Hãy dán ít nhất 1 link YouTube hoặc chọn file local.")
            return
        snap = self._collect_snapshot()
        if len(lines) >= 2:
            self.queue.add({
                "source": f"[Gộp {len(lines)} video] {lines[0][:38]}",
                "sources": lines,
                "config_snapshot": snap,
            })
        else:
            self.queue.add({"source": lines[0], "config_snapshot": snap})
        self.src_input.clear()
        self._refresh_queue_table()

    def _refresh_queue_table(self):
        jobs = self.queue.snapshot()
        self.q_table.setRowCount(0)
        for j in jobs:
            snap = j.get("config_snapshot") or {}
            r = self.q_table.rowCount()
            self.q_table.insertRow(r)
            self.q_table.setItem(r, 0, QTableWidgetItem(str(j.get("status", "pending"))))
            extra_n = int(snap.get("auto_channel_extra_count") or 0)
            extra_tag = f" • +{extra_n} kênh" if extra_n > 0 else ""
            meta = f"{snap.get('country_locale', 'en-US')} • {snap.get('duration_percent', 15)}%{extra_tag} • {snap.get('hook_placement', 'start_and_middle')}"
            self.q_table.setItem(r, 1, QTableWidgetItem(meta))
            it = QTableWidgetItem(str(j.get("source", "")))
            it.setData(Qt.ItemDataRole.UserRole, j.get("id"))
            self.q_table.setItem(r, 2, it)

    def _remove_selected_queue(self):
        rows = self.q_table.selectionModel().selectedRows()
        for idx in sorted([r.row() for r in rows], reverse=True):
            jid = self.q_table.item(idx, 2).data(Qt.ItemDataRole.UserRole)
            if jid:
                self.queue.remove(jid)
        self._refresh_queue_table()

    def _retry_queue_jobs(self, job_ids: list[str] | None = None, auto_start: bool = True):
        """Reset selected (or all failed/stopped) queue jobs back to pending and optionally start queue."""
        target_ids: list[str] = list(job_ids or [])
        if not target_ids:
            sel_rows = self.q_table.selectionModel().selectedRows()
            for r in sel_rows:
                it = self.q_table.item(r.row(), 2)
                if it and it.data(Qt.ItemDataRole.UserRole):
                    target_ids.append(str(it.data(Qt.ItemDataRole.UserRole)))
        if not target_ids:
            # No row selected → automatically pick all failed / stopped jobs
            for j in self.queue.snapshot():
                if str(j.get("status") or "").lower() in ("failed", "stopped", "error"):
                    target_ids.append(str(j.get("id")))
        if not target_ids:
            QMessageBox.information(self, "Không có video lỗi", "Không có dòng nào đang chọn hoặc bị lỗi (failed) để chạy lại.")
            return
        for jid in target_ids:
            self.queue.update(jid, status="pending", error="")
        self._refresh_queue_table()
        if auto_start and not (self.worker and self.worker.isRunning()):
            self._run_queue()

    def _get_job_links_text(self, job: dict[str, Any]) -> str:
        srcs = job.get("sources")
        if isinstance(srcs, list) and srcs:
            return "\n".join(str(s).strip() for s in srcs if str(s).strip())
        return str(job.get("source") or "").strip()

    def _show_queue_job_config(self, jid: str):
        """Show the exact saved config_snapshot + copyable full links + 1-click load back to input box."""
        job = next((j for j in self.queue.snapshot() if str(j.get("id")) == str(jid)), None)
        if not job:
            return
        snap = job.get("config_snapshot") or {}
        ft = snap.get("frame_transform") or {}
        extra_n = int(snap.get("auto_channel_extra_count") or 0)
        links_txt = self._get_job_links_text(job)
        lines = [
            f"Link gốc:\n{links_txt}\n",
            f"Trạng thái: {job.get('status', 'pending')}",
            f"Quốc gia / Giọng: {snap.get('country_locale', 'en-US')}  •  {'AI tự chọn' if snap.get('auto_voice_by_ai', True) else (snap.get('voice_id') or 'Mặc định')}",
            f"Thời lượng: {snap.get('duration_percent', 15)}%  •  Gom cùng kênh: {'+' + str(extra_n) + ' video' if extra_n > 0 else 'Tắt (0)'}",
            f"Hook: {snap.get('hook_placement', 'start_and_middle')}  •  Max Quality AI: {'Bật' if snap.get('max_quality_ai') else 'Tắt'}",
            f"Tốc độ: {snap.get('final_speed', 1.0)}x  •  Âm lượng: {snap.get('final_volume_pct', 100)}%",
            f"Khung hình: {ft.get('ratio', 'original')}  •  Lật gương: {'Bật' if snap.get('random_mirror') else 'Tắt'}",
            f"Đầu ra: {snap.get('output_mode', 'render_form')}",
        ]
        if job.get("error"):
            lines.append(f"\nLỗi gần nhất:\n{job.get('error')}")
        box = QMessageBox(self)
        box.setWindowTitle("Cấu hình riêng của video")
        box.setText("\n".join(lines))
        box.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        btn_copy = box.addButton("📋 Copy Link", QMessageBox.ButtonRole.ActionRole)
        btn_load = box.addButton("✏ Đưa lên ô nhập để chỉnh lại", QMessageBox.ButtonRole.ActionRole)
        box.addButton("Đóng", QMessageBox.ButtonRole.AcceptRole)
        box.exec()
        if box.clickedButton() == btn_copy:
            QApplication.clipboard().setText(links_txt)
            self.lbl_status.setText("📋 Đã copy link vào Clipboard!")
        elif box.clickedButton() == btn_load:
            self.src_input.setPlainText(links_txt)
            self.lbl_status.setText("✏ Đã đưa link lên ô nhập để bạn chỉnh lại cấu hình!")

    def _on_queue_double_clicked(self, row: int, _col: int):
        it_src = self.q_table.item(row, 2)
        if not it_src:
            return
        jid = it_src.data(Qt.ItemDataRole.UserRole)
        if jid:
            self._show_queue_job_config(str(jid))

    def _on_queue_context_menu(self, pos):
        from PySide6.QtWidgets import QMenu

        idx = self.q_table.indexAt(pos)
        menu = QMenu(self)
        jid = ""
        job = None
        if idx.isValid():
            it_src = self.q_table.item(idx.row(), 2)
            jid = str(it_src.data(Qt.ItemDataRole.UserRole) or "") if it_src else ""
            if jid:
                job = next((j for j in self.queue.snapshot() if str(j.get("id")) == jid), None)
        act_cfg = menu.addAction("👁 Xem cấu hình & link video này") if jid else None
        act_copy = menu.addAction("📋 Copy Link") if job else None
        act_load = menu.addAction("✏ Đưa link lên ô nhập để chỉnh lại") if job else None
        act_one = menu.addAction("🔄 Chạy lại video này") if jid else None
        act_all_fail = menu.addAction("🔄 Chạy lại TẤT CẢ video bị lỗi (failed)")
        act_del = menu.addAction("🗑 Xóa dòng này") if jid else None
        chosen = menu.exec(self.q_table.viewport().mapToGlobal(pos))
        if chosen is None:
            return
        if act_cfg and chosen == act_cfg and jid:
            self._show_queue_job_config(jid)
        elif act_copy and chosen == act_copy and job:
            QApplication.clipboard().setText(self._get_job_links_text(job))
            self.lbl_status.setText("📋 Đã copy link vào Clipboard!")
        elif act_load and chosen == act_load and job:
            self.src_input.setPlainText(self._get_job_links_text(job))
            self.lbl_status.setText("✏ Đã đưa link lên ô nhập để bạn chỉnh lại cấu hình!")
        elif act_one and chosen == act_one and jid:
            self._retry_queue_jobs([jid], auto_start=True)
        elif chosen == act_all_fail:
            self._retry_queue_jobs(None, auto_start=True)
        elif act_del and chosen == act_del and jid:
            self.queue.remove(jid)
            self._refresh_queue_table()

    def _persist_input_links(self):
        if hasattr(self, "src_input"):
            self.cfg["last_input_links"] = self.src_input.toPlainText().strip()
            save_config(self.cfg)

    def _run_immediate(self):
        if self.worker and self.worker.isRunning():
            QMessageBox.warning(self, "Đang chạy", "Hệ thống đang chạy video khác. Hãy thêm vào hàng đợi!")
            return
        self._persist_input_links()
        lines = [ln.strip() for ln in self.src_input.toPlainText().splitlines() if ln.strip()]
        if not lines:
            QMessageBox.information(self, "Thiếu link", "Hãy dán link YouTube vào ô trên trước khi bấm Chạy.")
            return
        snap = self._collect_snapshot()
        if len(lines) >= 2:
            jobs = [{
                "id": "",
                "source": f"[Gộp {len(lines)} video] {lines[0][:38]}",
                "sources": lines,
                "config_snapshot": snap,
            }]
        else:
            jobs = [{"id": "", "source": lines[0], "config_snapshot": snap}]
        self._start_worker(jobs, queue_obj=None)

    def _run_queue(self):
        if self.worker and self.worker.isRunning():
            QMessageBox.warning(self, "Đang chạy", "Hàng đợi đang chạy.")
            return
        pending = [j for j in self.queue.snapshot() if j.get("status") == "pending"]
        if not pending:
            QMessageBox.information(self, "Hàng đợi trống", "Không có video nào đang chờ (pending).")
            return
        self._start_worker(pending, queue_obj=self.queue)

    def _start_worker(self, jobs: list[dict[str, Any]], queue_obj: JobQueue | None):
        self.log_view.clear()
        self.prog_bar.setValue(0)
        self.worker = PipelineWorker(jobs, queue_obj=queue_obj)
        self.worker.log_msg.connect(self._append_log)
        self.worker.progress.connect(self._on_progress)
        self.worker.job_done.connect(self._on_job_done)
        self.worker.job_error.connect(self._on_job_error)
        self.worker.queue_finished.connect(self._on_queue_finished)
        self.worker.media_loaded.connect(self._on_worker_media_loaded)
        self.worker.request_frame_edit.connect(self._on_worker_request_frame_edit)
        self.worker.start()

    def _on_worker_request_frame_edit(self, video_path: str, cur_ft: dict[str, Any]):
        if video_path and os.path.isfile(video_path):
            self._on_worker_media_loaded(video_path)
        dlg = FrameStudioDialog(
            initial_transform=cur_ft or self.frame_transform,
            parent=self,
            sample_video_path=video_path or self._resolve_latest_sample_video(),
            confirm_label="▶  Lưu & Chạy Tiếp",
        )
        if dlg.exec() == QDialog.DialogCode.Accepted:
            updated = dlg.result_transform()
            self.frame_transform = updated
            self.cfg["default_frame_transform"] = updated
            save_config(self.cfg)
            self.lbl_frame_summary.setText(f"Khung hình: {format_frame_summary(updated)}")
            self._refresh_active_cfg_summary()
            if self.worker:
                self.worker.provide_frame_edit_result(updated)
        else:
            if self.worker:
                self.worker.provide_frame_edit_result(None)

    def _stop_worker(self):
        if self.worker and self.worker.isRunning():
            old_w = self.worker
            old_w.request_stop()
            self._append_log("⏹ Đang ngắt ngay tiến trình đang chạy...", logging.WARNING)
            QApplication.processEvents()
            # Give worker up to 1.5s to exit cleanly; if blocked on a network socket, detach it so user can run immediately!
            if not old_w.wait(1500):
                try:
                    old_w.blockSignals(True)
                except Exception:
                    pass
                if not hasattr(self, "_abandoned_workers"):
                    self._abandoned_workers = []
                self._abandoned_workers.append(old_w)
                self._abandoned_workers = [w for w in self._abandoned_workers if w.isRunning()]
            self.worker = None
            # Reset any 'running' queue job back to 'pending' so user can restart cleanly right away
            try:
                for j in self.queue.snapshot():
                    if str(j.get("status") or "").lower() == "running":
                        self.queue.update(str(j.get("id")), status="pending")
            except Exception:
                pass
            try:
                from core.cancel_manager import reset_cancel
                reset_cancel()
            except Exception:
                pass
            self._refresh_queue_table()
            self.lbl_status.setText("⏹ Đã dừng tiến trình — sẵn sàng chạy lại ngay!")
            self._append_log("⏹ Đã dừng xong — bạn có thể bấm Chạy lại ngay lập tức!", logging.WARNING)

    def _on_progress(self, pct: int, text: str):
        self.prog_bar.setValue(pct)
        self.lbl_status.setText(text)
        self._refresh_queue_table()

    def _on_job_done(self, res: dict[str, Any]):
        self._append_log(f"✅ HOÀN TẤT [{res.get('country_locale')} | {res.get('voice_id')}]: {res.get('output_mp4')}", logging.INFO)
        if res.get("capcut_draft_path"):
            self._append_log(f"📦 DỰ ÁN CAPCUT PC: {res['capcut_draft_path']}", logging.INFO)
        self._refresh_queue_table()
        self._refresh_agy_quota()

    def _on_job_error(self, err: str):
        self._append_log(f"❌ {err}", logging.ERROR)
        self._refresh_queue_table()

    def _on_queue_finished(self, ok_cnt: int, err_cnt: int):
        self.lbl_status.setText(f"Hoàn tất: {ok_cnt} thành công, {err_cnt} lỗi.")
        self._refresh_queue_table()
        pending = getattr(self, "_pending_update", None)
        if pending:
            self._pending_update = None
            try:
                from core import update_manager
                pkg_path, new_ver, rt_upd = pending
                self._append_log(f"🚀 Hàng chờ đã xong → Tự động lên bản v{new_ver} và khởi động lại...")
                update_manager.launch_updater(pkg_path, new_ver, runtime_update=rt_upd)
                QApplication.quit()
                return
            except Exception:
                pass
        QMessageBox.information(self, "Hoàn tất", f"Đã chạy xong!\nThành công: {ok_cnt}\nLỗi: {err_cnt}")

    # ------------------------------------------------------------------ SETTINGS HANDLERS
    def _run_agy_auth(self, mode: str):
        if self.agy_worker and self.agy_worker.isRunning():
            return
        for b in (self.btn_agy_login, self.btn_agy_logout, self.btn_agy_check):
            b.setEnabled(False)
        msg_map = {
            "login": "⏳ Đang mở cửa sổ Antigravity CLI để đăng nhập Google...",
            "logout": "⏳ Đang mở cửa sổ Antigravity CLI để đổi tài khoản...",
            "check": "⏳ Đang kiểm tra phiên đăng nhập (agy models)...",
        }
        self.lbl_agy_status.setText(msg_map.get(mode, "⏳ Đang xử lý..."))
        self.agy_worker = AgyAuthWorker(mode=mode)
        self.agy_worker.status_ready.connect(lambda ok, detail, m=mode: self._on_agy_auth_done(ok, detail, m))
        self.agy_worker.start()

    def _on_agy_auth_done(self, ok: bool, detail: str, mode: str):
        for b in (self.btn_agy_login, self.btn_agy_logout, self.btn_agy_check):
            b.setEnabled(True)
        if ok:
            self.lbl_agy_status.setText("🟢 Đã đăng nhập Google • Antigravity CLI sẵn sàng")
            self.lbl_agy_status.setStyleSheet("color: #34d399; font-size: 12px; font-weight: 600;")
            self.lbl_sb_agy.setText("● agy CLI: Sẵn sàng")
            self.lbl_sb_agy.setStyleSheet("color: #34d399; font-size: 11.5px; padding: 2px 6px;")
            self._refresh_agy_quota()
            if mode == "check":
                QMessageBox.information(self, "Antigravity CLI OK", f"✅ Kết nối Antigravity CLI thành công!\n\n{detail[:500]}")
        else:
            self.lbl_agy_status.setText("🔴 Chưa đăng nhập hoặc phiên đã hết hạn")
            self.lbl_agy_status.setStyleSheet("color: #f87171; font-size: 12px; font-weight: 600;")
            self.lbl_sb_agy.setText("● agy CLI: Chưa đăng nhập")

    def _refresh_agy_quota(self):
        if getattr(self, "quota_worker", None) and self.quota_worker.isRunning():
            return
        if hasattr(self, "btn_agy_quota"):
            self.btn_agy_quota.setEnabled(False)
            self.btn_agy_quota.setText("⏳ Đang đọc...")
        self.quota_worker = AgyQuotaWorker()
        self.quota_worker.quota_ready.connect(self._on_agy_quota_ready)
        self.quota_worker.start()

    @staticmethod
    def _format_reset_info(iso_utc: str) -> str:
        """Convert ISO-8601 UTC reset timestamp into ultra-compact countdown (e.g. 3h11p, 3d5h)."""
        from datetime import datetime, timezone

        raw = (iso_utc or "").strip()
        if not raw or raw.startswith("1970-"):
            return ""
        try:
            dt_utc = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            rem = int((dt_utc - datetime.now(timezone.utc)).total_seconds())
            if rem <= 0:
                return "0p"
            days, rem = divmod(rem, 86400)
            hrs, rem = divmod(rem, 3600)
            mins = max(1, rem // 60)
            if days > 0:
                return f"{days}d{hrs}h"
            if hrs > 0:
                return f"{hrs}h{mins:02d}p"
            return f"{mins}p"
        except Exception:
            return ""

    def _on_agy_quota_ready(self, info: dict[str, Any]):
        if hasattr(self, "btn_agy_quota"):
            self.btn_agy_quota.setEnabled(True)
            self.btn_agy_quota.setText("📊 Xem Quota %")
        if info.get("ok"):
            g5 = info.get("gemini_5h")
            gw = info.get("gemini_week")
            s5 = f"{g5}%" if g5 is not None else "—"
            sw = f"{gw}%" if gw is not None else "—"
            r5 = self._format_reset_info(info.get("gemini_5h_reset", ""))
            rw = self._format_reset_info(info.get("gemini_week_reset", ""))

            p5 = f"{r5} {s5}".strip()
            pw = f"{rw} {sw}".strip()
            compact = f"⚡ {p5} - {pw}"

            color = "#34d399" if (g5 is None or g5 >= 30) else ("#fbbf24" if g5 >= 10 else "#f87171")
            self.lbl_sb_quota.setText(compact)
            self.lbl_sb_quota.setStyleSheet(f"color: {color}; font-size: 11px; font-weight: 600; padding: 1px 6px 8px 6px;")
            self.lbl_agy_quota.setText(compact)
            self.lbl_agy_quota.setStyleSheet(
                f"background:#0b0d12; border:1px solid #1f2433; border-radius:6px; padding:6px 10px; color:{color}; font-size:12px; font-weight:600;"
            )
        else:
            err = str(info.get("error") or "Chưa đăng nhập")[:90]
            self.lbl_sb_quota.setText("⚡ Quota: —")
            self.lbl_sb_quota.setStyleSheet("color: #94a3b8; font-size: 11px; padding: 1px 6px 8px 6px;")
            self.lbl_agy_quota.setText(f"⚪ Chưa lấy được Quota ({err})")
            self.lbl_sb_agy.setStyleSheet("color: #f87171; font-size: 11.5px; padding: 2px 6px 8px 6px;")
            QMessageBox.warning(self, "Antigravity CLI", f"Chưa đăng nhập hoặc lỗi:\n{detail[:500]}")

    def _run_firefox_cookie_grab(self, reset_profile: bool = True):
        if self.ff_worker and self.ff_worker.isRunning():
            return
        self.btn_grab_ff.setEnabled(False)
        out_cookie = DATA_DIR / "youtube_cookies.txt"
        self.ff_worker = FirefoxCookieWorker(out_path=out_cookie, reset_profile=reset_profile)
        self.ff_worker.status_update.connect(lambda s: self.lbl_ff_status.setText(s))
        self.ff_worker.finished_result.connect(self._on_firefox_cookie_done)
        self.ff_worker.start()

    def _on_firefox_cookie_done(self, ok: bool, msg: str, saved_path: str):
        self.btn_grab_ff.setEnabled(True)
        if ok:
            self.lbl_ff_status.setText(f"🟢 {msg}")
            self.lbl_ff_status.setStyleSheet("color: #34d399; font-size: 12px; font-weight: 600;")
            self.cfg["cookie_mode"] = "firefox"
            self.cfg["use_firefox_cookies"] = True
            self.cfg["youtube_cookie_file"] = saved_path
            save_config(self.cfg)
            # Auto-upload fresh cookie to shared Google Sheet if Cloud Sync is configured
            from core import cloud_sync as _cs
            sync_url, _sec, _own = _cs.get_sync_settings(self.cfg)
            if sync_url:
                self._run_cloud_sync(mode="upload_cookie", silent=True)
                QMessageBox.information(
                    self,
                    "Lấy Cookie Thành Công",
                    f"✅ {msg}\n\n☁️ Đang tự động đẩy Cookie mới lên Google Sheet dùng chung!",
                )
            else:
                QMessageBox.information(self, "Lấy Cookie Thành Công", f"✅ {msg}")
        else:
            self.lbl_ff_status.setText(f"🔴 {msg}")
            self.lbl_ff_status.setStyleSheet("color: #f87171; font-size: 12px; font-weight: 600;")
            QMessageBox.warning(self, "Lấy Cookie Firefox", msg)

    def _clear_firefox_cookie(self):
        ck = DATA_DIR / "youtube_cookies.txt"
        if ck.is_file():
            try:
                ck.unlink()
            except OSError:
                pass
        if FIREFOX_DEDICATED_PROFILE.exists():
            shutil.rmtree(FIREFOX_DEDICATED_PROFILE, ignore_errors=True)
        self.cfg["use_firefox_cookies"] = False
        self.cfg["youtube_cookie_file"] = ""
        save_config(self.cfg)
        self._refresh_cookie_status_label()
        QMessageBox.information(self, "Đã xóa", "🧹 Đã xóa Cookie và Profile Firefox riêng.")

    def _test_firefox_cookie(self):
        saved_cookie = DATA_DIR / "youtube_cookies.txt"
        if not saved_cookie.is_file():
            QMessageBox.warning(self, "Chưa có Cookie", "Hãy bấm 'Đăng nhập YouTube (Profile mới)' trước.")
            return
        try:
            import yt_dlp
            from core.downloader_processor import DownloaderProcessor

            opts = DownloaderProcessor.apply_cookies_to_opts({
                "cookiefile": str(saved_cookie.resolve()),
                "quiet": True,
                "no_warnings": True,
                "skip_download": True,
                "ignore_no_formats_error": True,
                "remote_components": ["ejs:github"],
            })
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info("https://www.youtube.com/watch?v=kn7P6-y5lhg", download=False)
            title = (info or {}).get("title") or "OK"
            vfmts = [f for f in ((info or {}).get("formats") or []) if f.get("vcodec") != "none"]
            max_h = max((int(f.get("height") or 0) for f in vfmts), default=0)
            if max_h < 360:
                raise RuntimeError("Cookie không giải được luồng video HD (có thể đã hết hạn).")
            QMessageBox.information(
                self,
                "Cookie Profile Riêng OK",
                f"✅ Cookie sống khỏe & giải được tới {max_h}p (Deno + IPv4)!\nVideo test: {title}\nSố định dạng video khả dụng: {len(vfmts)}",
            )
        except Exception as exc:
            QMessageBox.warning(self, "Cookie lỗi", f"Cookie không hợp lệ hoặc đã hết hạn:\n{exc}")

    def _pick_cookie_file(self):
        fp, _ = QFileDialog.getOpenFileName(self, "Chọn file cookies.txt", "", "Cookie Text (*.txt);;All (*.*)")
        if fp:
            self.edt_cookie_file.setText(fp)

    def _test_cookie_file(self):
        fp = self.edt_cookie_file.text().strip()
        if not fp or not os.path.isfile(fp):
            QMessageBox.warning(self, "Thiếu file", "Hãy bấm 'Chọn file...' để chọn file cookies.txt hợp lệ trước.")
            return
        try:
            import yt_dlp
            opts = {
                "cookiefile": fp,
                "quiet": True,
                "no_warnings": True,
                "skip_download": True,
                "source_address": "0.0.0.0",
            }
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info("https://www.youtube.com/watch?v=dQw4w9WgXcQ", download=False)
            QMessageBox.information(self, "File Cookie OK", f"✅ File cookies.txt hoạt động tốt!\nVideo test: {(info or {}).get('title')}")
        except Exception as exc:
            QMessageBox.warning(self, "File Cookie lỗi", f"File cookie không hợp lệ hoặc đã hết hạn:\n{exc}")

    def _scan_capcut_folders(self):
        if self.cc_scan_worker and self.cc_scan_worker.isRunning():
            return
        self.btn_cc_scan.setEnabled(False)
        self.btn_cc_scan.setText("⏳ Đang quét...")
        self.lbl_cc_status.setText("⏳ Đang quét toàn bộ các ổ đĩa tìm thư mục project CapCut...")
        self.cc_scan_worker = CapCutScanWorker()
        self.cc_scan_worker.finished_scan.connect(self._on_capcut_scan_done)
        self.cc_scan_worker.start()

    def _on_capcut_scan_done(self, results: list[dict[str, Any]]):
        self.btn_cc_scan.setEnabled(True)
        self.btn_cc_scan.setText("🔍 Quét toàn PC")
        if not results:
            self.lbl_cc_status.setText("🔴 Không tìm thấy thư mục dự án CapCut nào trên PC.")
            QMessageBox.warning(self, "Quét CapCut", "Không tìm thấy thư mục chứa project CapCut trên máy.\nHãy mở CapCut PC tạo thử 1 project hoặc chọn thư mục thủ công.")
            return

        if len(results) == 1:
            chosen = results[0]
        else:
            items = [f"{r['path']}  ({r['project_count']} project • {r['reason']})" for r in results]
            picked, ok = QInputDialog.getItem(
                self,
                f"Tìm thấy {len(results)} thư mục CapCut",
                "Chọn thư mục chứa project CapCut muốn dùng:",
                items,
                0,
                False,
            )
            if not ok or not picked:
                self.lbl_cc_status.setText(f"Tìm thấy {len(results)} thư mục CapCut.")
                return
            chosen = results[items.index(picked)]

        self.edt_cc_dir.setText(chosen["path"])
        self.cfg["capcut_drafts_dir"] = chosen["path"]
        save_config(self.cfg)
        self.lbl_cc_status.setText(f"🟢 Đã chọn: {chosen['path']} ({chosen['project_count']} project)")
        self.lbl_cc_status.setStyleSheet("color: #34d399; font-size: 12px; font-weight: 600;")

    def _pick_capcut_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Chọn thư mục CapCut Drafts", self.edt_cc_dir.text())
        if d:
            self.edt_cc_dir.setText(d)

    def _open_capcut_dir(self):
        d = Path(self.edt_cc_dir.text().strip() or default_capcut_drafts_dir())
        d.mkdir(parents=True, exist_ok=True)
        os.startfile(str(d))

    def _current_ai_backend(self) -> str:
        if hasattr(self, "ai_grp"):
            cid = self.ai_grp.checkedId()
            if cid == 1:
                return "codex"
            if cid == 2:
                return "claude"
            return "agy"
        return str(self.cfg.get("ai_backend") or "agy").strip().lower()

    def _on_ai_backend_toggled(self, btn_id: int, save_now: bool = True):
        is_codex = (btn_id == 1)
        is_claude = (btn_id == 2)
        self.agy_panel.setVisible(not is_codex and not is_claude)
        self.codex_panel.setVisible(is_codex)
        if hasattr(self, "claude_panel"):
            self.claude_panel.setVisible(is_claude)
        if save_now:
            self.cfg = load_config()
            self.cfg["ai_backend"] = "codex" if is_codex else ("claude" if is_claude else "agy")
            save_config(self.cfg)
        if is_codex:
            self.lbl_sb_agy.setText("● AI: Codex CLI")
            self.lbl_sb_agy.setStyleSheet("color: #38bdf8; font-size: 11.5px; padding: 2px 6px;")
            self.lbl_sb_quota.setText("🧠 ChatGPT / Codex")
            self.lbl_sb_quota.setStyleSheet("color: #93c5fd; font-size: 11px; font-weight: 600; padding: 1px 6px 8px 6px;")
        elif is_claude:
            self.lbl_sb_agy.setText("● AI: Claude Code")
            self.lbl_sb_agy.setStyleSheet("color: #c084fc; font-size: 11.5px; padding: 2px 6px;")
            self.lbl_sb_quota.setText("🟣 Claude Code CLI")
            self.lbl_sb_quota.setStyleSheet("color: #d8b4fe; font-size: 11px; font-weight: 600; padding: 1px 6px 8px 6px;")
        else:
            self.lbl_sb_agy.setText("● AI: AGY Hydrogen")
            self.lbl_sb_agy.setStyleSheet("color: #34d399; font-size: 11.5px; padding: 2px 6px;")
        self._refresh_active_cfg_summary()

    def _test_claude_cli(self):
        if self.ai_test_worker and self.ai_test_worker.isRunning():
            QMessageBox.information(self, "Đang kiểm tra", "⏳ Đang kiểm tra kết nối AI ở nền, vui lòng chờ xong...")
            return
        self.cfg = load_config()
        keys = list(self.cfg.get("claude_api_keys") or [])
        self.btn_test_claude.setEnabled(False)
        self.btn_test_claude.setText("⏳ Đang test ngầm...")
        self.lbl_claude_status.setText("⏳ Đang kiểm tra kết nối Claude Code CLI ở nền (GUI vẫn mượt)...")
        self.lbl_claude_status.setStyleSheet("color: #fbbf24; font-size: 12px; font-weight: 600;")
        self.ai_test_worker = AiTestWorker("claude", keys)
        self.ai_test_worker.finished_test.connect(self._on_ai_test_done)
        self.ai_test_worker.start()

    def _on_ai_test_done(self, target: str, ok: bool, msg: str):
        if target == "codex":
            self.btn_test_codex.setEnabled(True)
            self.btn_test_codex.setText("🧪 Kiểm tra Codex CLI")
            lbl = self.lbl_codex_status
            title_ok, title_err = "Codex CLI OK", "Lỗi Codex CLI"
        else:
            self.btn_test_claude.setEnabled(True)
            self.btn_test_claude.setText("🧪 Kiểm tra Claude Code")
            lbl = self.lbl_claude_status
            title_ok, title_err = "Claude Code OK", "Lỗi Claude Code"
        if ok:
            self.cfg = load_config()
            self.cfg["ai_backend"] = target
            save_config(self.cfg)
            lbl.setText(f"🟢 {msg}")
            lbl.setStyleSheet("color: #34d399; font-size: 12px; font-weight: 600;")
            QMessageBox.information(self, title_ok, f"✅ {msg}")
        else:
            lbl.setText(f"🔴 {msg}")
            lbl.setStyleSheet("color: #f87171; font-size: 12px; font-weight: 600;")
            QMessageBox.warning(self, title_err, msg)

    def _install_cli_auto(self, target: str):
        if self.cli_install_worker and self.cli_install_worker.isRunning():
            QMessageBox.information(self, "Đang cài đặt", "⏳ Đang tiến hành cài đặt CLI ở nền, vui lòng chờ xong...")
            return
        btn = self.btn_install_codex if target == "codex" else self.btn_install_claude
        lbl = self.lbl_codex_status if target == "codex" else self.lbl_claude_status
        title = "Codex CLI" if target == "codex" else "Claude Code CLI"
        btn.setEnabled(False)
        btn.setText("⏳ Đang cài...")
        lbl.setText(f"⏳ Đang tự động cài Node.js (nếu thiếu) & {title} — vui lòng đợi 15–60 giây...")
        lbl.setStyleSheet("color: #fbbf24; font-size: 12px; font-weight: 600;")
        self.cli_install_worker = CliInstallWorker(target)
        self.cli_install_worker.finished_install.connect(self._on_cli_install_done)
        self.cli_install_worker.start()

    def _on_cli_install_done(self, target: str, ok: bool, msg: str):
        btn = self.btn_install_codex if target == "codex" else self.btn_install_claude
        lbl = self.lbl_codex_status if target == "codex" else self.lbl_claude_status
        btn.setEnabled(True)
        btn.setText("⬇ Tự cài Codex CLI" if target == "codex" else "⬇ Tự cài Claude Code")
        if ok:
            lbl.setText(f"🟢 {msg}")
            lbl.setStyleSheet("color: #34d399; font-size: 12px; font-weight: 600;")
            QMessageBox.information(self, "Cài Đặt Thành Công", f"✅ {msg}")
        else:
            lbl.setText(f"🔴 {msg}")
            lbl.setStyleSheet("color: #f87171; font-size: 12px; font-weight: 600;")
            QMessageBox.warning(self, "Cài Đặt Thất Bại", msg)

    def _on_codex_model_changed(self):
        if not hasattr(self, "cmb_codex_model"):
            return
        self.cfg = load_config()
        self.cfg["codex_preferred_model"] = str(self.cmb_codex_model.currentData() or "").strip()
        save_config(self.cfg)
        self._refresh_active_cfg_summary()

    def _open_codex_config(self):
        cfg_file = Path.home() / ".codex" / "config.toml"
        cfg_file.parent.mkdir(parents=True, exist_ok=True)
        if not cfg_file.is_file():
            cfg_file.write_text("", encoding="utf-8")
        os.startfile(str(cfg_file))

    def _collect_codex_keys(self) -> list[str]:
        if not hasattr(self, "txt_codex_keys"):
            return list(self.cfg.get("codex_api_keys") or [])
        return [ln.strip() for ln in self.txt_codex_keys.toPlainText().splitlines() if ln.strip()]

    def _test_codex_cli(self):
        if self.ai_test_worker and self.ai_test_worker.isRunning():
            QMessageBox.information(self, "Đang kiểm tra", "⏳ Đang kiểm tra kết nối AI ở nền, vui lòng chờ xong...")
            return
        self.cfg = load_config()
        keys = self._collect_codex_keys()
        self.btn_test_codex.setEnabled(False)
        self.btn_test_codex.setText("⏳ Đang test ngầm...")
        self.lbl_codex_status.setText("⏳ Đang kiểm tra kết nối Codex CLI ở nền (GUI vẫn mượt)...")
        self.lbl_codex_status.setStyleSheet("color: #fbbf24; font-size: 12px; font-weight: 600;")
        self.ai_test_worker = AiTestWorker("codex", keys)
        self.ai_test_worker.finished_test.connect(self._on_ai_test_done)
        self.ai_test_worker.start()

    def _run_cloud_sync(self, mode: str = "pull", silent: bool = False, force_cookie: bool = False):
        if self.sync_worker and self.sync_worker.isRunning():
            return
        url = self.edt_sync_url.text().strip() if hasattr(self, "edt_sync_url") else ""
        secret = self.edt_sync_secret.text().strip() if hasattr(self, "edt_sync_secret") else ""
        owner = self.edt_sync_owner.text().strip() if hasattr(self, "edt_sync_owner") else ""
        if not silent and hasattr(self, "edt_sync_url"):
            self.cfg["cloud_sync_url"] = url
            self.cfg["cloud_sync_secret"] = secret
            self.cfg["cloud_owner_name"] = owner
            save_config(self.cfg)
        if not url:
            from core import cloud_sync as _cs
            url, secret, owner = _cs.get_sync_settings(self.cfg)
        if not url:
            if not silent:
                QMessageBox.information(self, "Chưa có URL Google Sheet", "Hãy dán URL Web App Google Sheet vào ô trên trước.")
            return
        if hasattr(self, "lbl_sync_status"):
            self.lbl_sync_status.setText("⏳ Đang đồng bộ với Google Sheet...")
        self.sync_worker = CloudSyncWorker(mode=mode, url=url, secret=secret, owner=owner, force_cookie=force_cookie)
        self.sync_worker.finished_sync.connect(lambda res, s=silent, m=mode: self._on_cloud_sync_done(res, s, m))
        self.sync_worker.start()

    def _on_cloud_sync_done(self, res: dict[str, Any], silent: bool, mode: str):
        if res.get("skipped"):
            return
        self.cfg = load_config()
        if res.get("ok"):
            if mode == "pull":
                keys = res.get("api_keys") or []
                ck_cnt = int(res.get("cookies_count") or 0)
                owner_applied = str(res.get("cookie_owner_applied") or "")
                txt = f"🟢 Cloud OK: {len(keys)} key Codex (gpt-6.1-sol), {ck_cnt} Cookie sống" + (
                    f" (đã nạp cookie của {owner_applied})" if owner_applied else ""
                )
                if hasattr(self, "lbl_codex_status"):
                    self.lbl_codex_status.setText(f"🟢 Cloud Keys: {len(keys)} key gpt-6.1-sol sẵn sàng (tự xoay vòng khi hết token)")
                    self.lbl_codex_status.setStyleSheet("color: #34d399; font-size: 12px; font-weight: 600;")
                self._refresh_cookie_status_label()
            else:
                txt = f"🟢 {res.get('message') or 'Đồng bộ thành công!'}"
                self._refresh_cookie_status_label()
            if not silent:
                QMessageBox.information(self, "Đồng Bộ Cloud Thành Công", txt)
        else:
            err = str(res.get("error") or "Đồng bộ thất bại")
            if hasattr(self, "lbl_sync_status"):
                self.lbl_sync_status.setText(f"🔴 {err}")
                self.lbl_sync_status.setStyleSheet("color: #f87171; font-size: 12px;")
            if not silent:
                QMessageBox.warning(self, "Lỗi Đồng Bộ Google Sheet", err)

    def _check_github_update(self, silent: bool = False):
        if self.upd_worker and self.upd_worker.isRunning():
            return
        if not silent:
            self.btn_check_update.setEnabled(False)
            self.btn_check_update.setText("⏳ Đang kiểm tra...")
        self.upd_worker = UpdateCheckWorker()
        self.upd_worker.finished_check.connect(lambda ok, m, err, s=silent: self._on_github_update_done(ok, m, err, silent=s))
        self.upd_worker.start()

    def _on_github_update_done(self, ok: bool, manifest: dict[str, Any], err: str, silent: bool = False):
        from core import update_manager

        self.btn_check_update.setEnabled(True)
        self.btn_check_update.setText(f"🔄  Cập nhật (v{update_manager.current_version()})")
        if not ok:
            if not silent:
                QMessageBox.warning(self, "Kiểm tra cập nhật", f"Không kiểm tra được bản cập nhật từ GitHub ({update_manager.github_repo()}):\n{err}")
            return
        if not manifest.get("available"):
            if not silent:
                QMessageBox.information(
                    self,
                    "Đã là bản mới nhất",
                    f"✅ Bạn đang dùng phiên bản mới nhất (v{manifest.get('current_version')}).",
                )
            return
        new_ver = str(manifest.get("version") or "")
        # Tự động tải bản cập nhật ở luồng nền (không làm đơ app, không cần tải tay!)
        self.btn_check_update.setEnabled(False)
        self.btn_check_update.setText(f"⬇️ Đang tự lên v{new_ver}...")
        self._append_log(f"🔄 Phát hiện bản mới v{new_ver} trên GitHub → Đang tự động tải cập nhật...")
        self._update_dl_worker = UpdateDownloadWorker(manifest)
        self._update_dl_worker.finished_download.connect(
            lambda dl_ok, pkg_path, mf, dl_err: self._on_update_downloaded(dl_ok, pkg_path, mf, dl_err, silent=silent)
        )
        self._update_dl_worker.start()

    def _on_update_downloaded(self, ok: bool, pkg_path: str, manifest: dict[str, Any], err: str, silent: bool = False):
        from core import update_manager

        new_ver = str(manifest.get("version") or "")
        if not ok or not pkg_path:
            self.btn_check_update.setEnabled(True)
            self.btn_check_update.setText(f"🔄  Cập nhật (v{update_manager.current_version()})")
            self._append_log(f"⚠️ Tự động tải bản v{new_ver} thất bại: {err}")
            if not silent:
                QMessageBox.warning(self, "Lỗi cập nhật", f"Tải bản cập nhật v{new_ver} thất bại:\n{err}")
            return

        active_worker = getattr(self, "worker", None)
        if active_worker is not None and active_worker.isRunning():
            self._pending_update = (Path(pkg_path), new_ver, bool(manifest.get("runtime_update")))
            self.btn_check_update.setEnabled(True)
            self.btn_check_update.setText(f"🔄 Xong job sẽ lên v{new_ver}")
            self._append_log(f"✅ Đã tải sẵn bản v{new_ver} — sẽ tự áp dụng ngay sau khi video hiện tại xong!")
            return

        try:
            self._append_log(f"🚀 Đang tự động áp dụng bản v{new_ver} và khởi động lại ReviewVideo Pro...")
            update_manager.launch_updater(Path(pkg_path), new_ver, runtime_update=bool(manifest.get("runtime_update")))
            QApplication.quit()
        except Exception as exc:
            self.btn_check_update.setEnabled(True)
            self.btn_check_update.setText(f"🔄  Cập nhật (v{update_manager.current_version()})")
            if not silent:
                QMessageBox.warning(self, "Lỗi cập nhật", f"Cài đặt bản cập nhật thất bại:\n{exc}")

    def _on_codex_provider_changed(self):
        prov = str(self.cmb_codex_provider.currentData() or "xingchi")
        if hasattr(self, "ar_box"):
            self.ar_box.setVisible(prov == "agentrouter")
        try:
            self.cfg = load_config()
            self.cfg["codex_provider"] = prov
            save_config(self.cfg)
        except Exception:
            pass
        self._refresh_active_cfg_summary()

    def _save_agentrouter_settings(self):
        keys = [ln.strip() for ln in self.edt_ar_keys.toPlainText().splitlines() if ln.strip()]
        self.cfg = load_config()
        self.cfg["codex_provider"] = "agentrouter"
        self.cfg["agentrouter_base_url"] = self.edt_ar_url.text().strip() or "https://agentrouter.org/v1"
        self.cfg["agentrouter_model"] = self.edt_ar_model.text().strip() or "gpt-6.2-sol"
        self.cfg["agentrouter_api_keys"] = keys
        self.cfg["agentrouter_api_key"] = keys[0] if keys else ""
        save_config(self.cfg)
        self._refresh_active_cfg_summary()
        QMessageBox.information(
            self,
            "Đã lưu AgentRouter",
            f"✅ Đã lưu {len(keys)} key AgentRouter ({self.cfg['agentrouter_model']}) — tự động xoay vòng khi hết/lỗi!",
        )

    def _save_settings(self):
        ck_exists = (DATA_DIR / "youtube_cookies.txt").is_file()
        self.cfg["ai_backend"] = self._current_ai_backend()
        if hasattr(self, "edt_sync_owner"):
            self.cfg["cloud_owner_name"] = self.edt_sync_owner.text().strip()
        self.cfg["cookie_mode"] = "firefox" if ck_exists else "off"
        self.cfg["use_firefox_cookies"] = ck_exists
        self.cfg["youtube_cookie_file"] = str(DATA_DIR / "youtube_cookies.txt") if ck_exists else ""
        self.cfg["capcut_drafts_dir"] = self.edt_cc_dir.text().strip()
        save_config(self.cfg)
        self._refresh_active_cfg_summary()
        QMessageBox.information(self, "Đã lưu", "✅ Đã lưu cài đặt.")


def main() -> int:
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ReviewVideoPro.Studio.v3")
        except Exception:
            pass
    app = QApplication(sys.argv)
    icon_ico = PROJECT_ROOT / "assets" / "app_icon.ico"
    if icon_ico.is_file():
        app.setWindowIcon(QIcon(str(icon_ico)))
    win = ReviewVideoApp()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
