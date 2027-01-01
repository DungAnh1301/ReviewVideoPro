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
from datetime import datetime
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
from core.channel_avatar import detect_source_platform, fetch_channel_info_and_avatar  # noqa: E402
from core.config_manager import DATA_DIR, OUTPUT_DIR, load_config, save_config  # noqa: E402
from core.voice_engine import VoiceEngine, list_capcut_voices  # noqa: E402
from core.api_pool import (  # noqa: E402
    DEFAULT_API_POOL_GID, DEFAULT_API_POOL_SHEET_ID, add_api_pool_entry,
    api_choice_groups, api_sources, apply_api_pool_entries, apply_api_pool_entry,
    can_use_legacy_api_pool,
    fetch_api_pool, legacy_api_pool_entries, model_names, normalize_api_pool_entry, save_local_models,
    source_row, update_api_models,
)
from review_engine.capcut_draft_exporter import default_capcut_drafts_dir, scan_capcut_draft_folders  # noqa: E402
from review_engine.pipeline import ReviewPipeline  # noqa: E402
from studios.frame_studio import FrameStudioDialog, format_frame_summary, normalize_frame_transform  # noqa: E402

from PySide6.QtCore import QSettings, QSize, Qt, QThread, QTimer, QUrl, Signal  # noqa: E402
from PySide6.QtGui import QColor, QDesktopServices, QFont, QIcon, QKeySequence, QPainter, QPainterPath, QPen, QPixmap, QShortcut  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QAbstractSpinBox,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

APP_USER_MODEL_ID = "ReviewVideoPro.Studio.v4"


def _load_studio_qicon() -> QIcon:
    ico_p = PROJECT_ROOT / "assets" / "app_icon.ico"
    png_p = PROJECT_ROOT / "assets" / "app_icon.png"
    icon = QIcon(str(ico_p)) if ico_p.is_file() else QIcon()
    if png_p.is_file():
        pm = QPixmap(str(png_p))
        if not pm.isNull():
            for sz in (16, 24, 32, 48, 64, 128, 256, 512):
                icon.addPixmap(pm.scaled(sz, sz, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
    return icon


def _stamp_lnk_app_user_model_id(lnk_path: Path, app_id: str, icon_res: str, relaunch_cmd: str, display_name: str) -> bool:
    """Write [MS-SHLLINK] PropertyStoreDataBlock (0xA0000009) so Windows 11 Taskbar resolves custom AppUserModelID icon."""
    import struct
    import uuid

    try:
        raw = lnk_path.read_bytes()
        if len(raw) < 76:
            return False
        hdr_size, = struct.unpack_from("<I", raw, 0)
        if hdr_size != 0x4C:
            return False
        if app_id.encode("utf-16-le") in raw and icon_res.encode("utf-16-le") in raw:
            return False  # Already stamped with exact AppUserModelID + icon!
        flags, = struct.unpack_from("<I", raw, 20)
        pos = 76
        if flags & 0x01:
            idlist_sz, = struct.unpack_from("<H", raw, pos)
            pos += 2 + idlist_sz
        if flags & 0x02:
            li_sz, = struct.unpack_from("<I", raw, pos)
            pos += li_sz
        is_unicode = bool(flags & 0x80)
        for bit in (0x04, 0x08, 0x10, 0x20, 0x40):
            if flags & bit:
                cch, = struct.unpack_from("<H", raw, pos)
                pos += 2 + (cch * 2 if is_unicode else cch)

        extra_start = pos
        kept_blocks = bytearray()
        while pos + 4 <= len(raw):
            blk_sz, = struct.unpack_from("<I", raw, pos)
            if blk_sz < 4:
                break
            blk_sig, = struct.unpack_from("<I", raw, pos + 4)
            if blk_sig != 0xA0000009:
                kept_blocks.extend(raw[pos : pos + blk_sz])
            pos += blk_sz

        def _enc_lpwstr(pid: int, text: str) -> bytes:
            u16 = (text + "\x00").encode("utf-16-le")
            cch = len(text) + 1
            pad_len = (4 - (len(u16) % 4)) % 4
            total_sz = 4 + 4 + 1 + 2 + 2 + 4 + len(u16) + pad_len
            return struct.pack("<IIBHHI", total_sz, pid, 0, 31, 0, cch) + u16 + (b"\x00" * pad_len)

        props = (
            _enc_lpwstr(5, app_id)
            + _enc_lpwstr(3, icon_res)
            + _enc_lpwstr(2, relaunch_cmd)
            + _enc_lpwstr(4, display_name)
            + struct.pack("<I", 0)
        )
        fmtid = uuid.UUID("{9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3}").bytes_le
        storage_body = struct.pack("<I", 0x53505331) + fmtid + props
        storage = struct.pack("<I", 4 + len(storage_body)) + storage_body + struct.pack("<I", 0)
        prop_block = struct.pack("<II", 8 + len(storage), 0xA0000009) + storage

        lnk_path.write_bytes(raw[:extra_start] + bytes(kept_blocks) + prop_block + struct.pack("<I", 0))
        return True
    except Exception:
        return False


def _ensure_windows_shell_shortcuts() -> None:
    """Ensure Start Menu & Desktop shortcuts carry matching AppUserModelID + DIB .ico for Windows 11 XAML Taskbar."""
    if os.name != "nt" or os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        return
    try:
        ico_p = (PROJECT_ROOT / "assets" / "app_icon.ico").resolve()
        exe_p = (PROJECT_ROOT / "ReviewVideoPro.exe").resolve()
        if not ico_p.is_file():
            return
        target = str(exe_p) if exe_p.is_file() else sys.executable
        start_lnk = Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "ReviewVideo Pro.lnk"
        desk_lnk = Path(os.environ.get("USERPROFILE", "")) / "Desktop" / "ReviewVideo Pro.lnk"

        if not start_lnk.is_file() and start_lnk.parent.is_dir():
            ps_create = (
                f"$s=(New-Object -ComObject WScript.Shell).CreateShortcut('{start_lnk}');"
                f"$s.TargetPath='{target}';$s.WorkingDirectory='{PROJECT_ROOT.resolve()}';"
                f"$s.IconLocation='{ico_p},0';$s.Save()"
            )
            subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_create],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                creationflags=0x08000000,
            )

        changed = False
        for lp in (start_lnk, desk_lnk):
            if lp.is_file():
                if _stamp_lnk_app_user_model_id(lp, APP_USER_MODEL_ID, f"{ico_p},0", f'"{target}"', "ReviewVideo Pro"):
                    changed = True
        if changed:
            import ctypes
            ctypes.windll.shell32.SHChangeNotify(0x08000000, 0, None, None)
    except Exception:
        pass


COUNTRIES = [
    ("[US] United States — English (en-US)", "en-US"),
    ("[VN] Việt Nam — Tiếng Việt (vi-VN)", "vi-VN"),
    ("[JP] Japan — 日本語 (ja-JP)", "ja-JP"),
    ("[CN] China — 中文 (zh-CN)", "zh-CN"),
    ("[ES] Spain / Latin — Español (es-ES)", "es-ES"),
    ("[DE] Germany — Deutsch (de-DE)", "de-DE"),
    ("[FR] France — Français (fr-FR)", "fr-FR"),
    ("[TH] Thailand — ไทย (th-TH)", "th-TH"),
    ("[ID] Indonesia — Bahasa (id-ID)", "id-ID"),
    ("[BR] Brazil — Português (pt-BR)", "pt-BR"),
]

MODERN_QSS = """
QMainWindow, QWidget {
    background-color: #0B0E14;
    color: #EDF2F7;
    font-family: "Segoe UI Variable Text", "Segoe UI", sans-serif;
    font-size: 13px;
}
QLabel {
    background: transparent;
}
QWidget#TransparentBox {
    background: transparent;
}
QFrame#Sidebar {
    background-color: #0E121A;
    border-right: 1px solid #1E2533;
}
QFrame#StudioStatusCard {
    background-color: #131823;
    border: 1px solid #202838;
    border-radius: 10px;
}
QFrame#TopStatusStrip {
    background-color: #111620;
    border: 1px solid #1E2636;
    border-radius: 10px;
}
QFrame#Card {
    background-color: #141923;
    border: 1px solid #212938;
    border-radius: 12px;
}
QFrame#CopyItemCard, QFrame#QueueRowCard {
    background-color: #10151F;
    border: 1px solid #1F2838;
    border-radius: 8px;
}
QFrame#CopyItemCard:hover, QFrame#QueueRowCard:hover {
    background-color: #161D2B;
    border: 1px solid #2E3B52;
}
QFrame#QueueRowCard[jobState="running"] {
    background-color: #121D33;
    border: 1px solid #2563EB;
}
QPushButton#MiniCopyBtn {
    background-color: #182030;
    border: 1px solid #2B364B;
    border-radius: 5px;
    padding: 2px 7px;
    min-height: 18px;
    max-height: 24px;
    color: #CBD5E1;
    font-size: 11px;
    font-weight: 600;
}
QPushButton#MiniCopyBtn:hover {
    background-color: #222D42;
    border-color: #3B82F6;
    color: #F8FAFC;
}
QPushButton#MiniCopyTagBtn {
    background-color: rgba(16, 185, 129, 0.12);
    border: 1px solid #059669;
    border-radius: 5px;
    padding: 2px 8px;
    min-height: 18px;
    max-height: 24px;
    color: #34D399;
    font-size: 11px;
    font-weight: 600;
}
QPushButton#MiniCopyTagBtn:hover {
    background-color: rgba(16, 185, 129, 0.24);
    border-color: #10B981;
    color: #6EE7B7;
}
QPushButton#MiniCopiedBtn {
    background-color: rgba(16, 185, 129, 0.22);
    border: 1px solid #10B981;
    border-radius: 5px;
    padding: 2px 7px;
    min-height: 18px;
    max-height: 24px;
    color: #6EE7B7;
    font-size: 11px;
    font-weight: 700;
}
QFrame#SegmentTrack {
    background-color: #0D1118;
    border: 1px solid #1E2534;
    border-radius: 9px;
}
QFrame#StickyFooter {
    background-color: #0F141D;
    border-top: 1px solid #1E2636;
}
QFrame#EmptyStateBox {
    background-color: #0E121A;
    border: 1px dashed #222B3C;
    border-radius: 9px;
}
QLabel#PageHeading {
    color: #F8FAFC;
    font-size: 14.5px;
    font-weight: 700;
}
QLabel#SectionTitle {
    color: #F1F5F9;
    font-size: 13.5px;
    font-weight: 700;
}
QLabel#FieldLabel {
    color: #CBD5E1;
    font-size: 12.5px;
    font-weight: 600;
}
QLabel#SubtleHint {
    color: #9AA8BC;
    font-size: 12px;
}
QLabel#CountBadge {
    background-color: #1B2333;
    border: 1px solid #2A354B;
    border-radius: 10px;
    padding: 2px 9px;
    color: #93C5FD;
    font-size: 11.5px;
    font-weight: 600;
}
QLabel#ConfigChip {
    background-color: #161D2B;
    border: 1px solid #253045;
    border-radius: 6px;
    padding: 3px 8px;
    color: #CBD5E1;
    font-size: 11.5px;
    font-weight: 600;
}
QLabel#StepPill {
    background-color: #111620;
    border: 1px solid #1F2737;
    border-radius: 6px;
    padding: 3px 8px;
    color: #64748B;
    font-size: 11.5px;
    font-weight: 600;
}
QLabel#StepPill[stepState="active"] {
    background-color: #172542;
    border: 1px solid #3B82F6;
    color: #DBEAFE;
}
QLabel#StepPill[stepState="done"] {
    background-color: #0E2620;
    border: 1px solid #059669;
    color: #6EE7B7;
}
QCheckBox {
    background: transparent;
    color: #E2E8F0;
    spacing: 9px;
    font-size: 12.5px;
    font-weight: 600;
    padding: 2px 0px;
}
QCheckBox::indicator {
    width: 17px;
    height: 17px;
    border-radius: 5px;
    border: 1.5px solid #64748B;
    background-color: #0B0E14;
}
QCheckBox::indicator:hover {
    border: 1.5px solid #60A5FA;
    background-color: #151E30;
}
QCheckBox::indicator:checked {
    border: 1.5px solid #3B82F6;
    background-color: #2563EB;
    image: url("__CHECK_ICON_PATH__");
}
QCheckBox:disabled {
    color: #64748B;
}
QCheckBox::indicator:disabled {
    border-color: #2D3748;
    background-color: #10141D;
}
QScrollBar:vertical {
    background: transparent;
    width: 8px;
    margin: 2px 0px;
}
QScrollBar::handle:vertical {
    background: #273145;
    border-radius: 4px;
    min-height: 28px;
}
QScrollBar::handle:vertical:hover {
    background: #3B4966;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
QScrollBar:horizontal {
    background: transparent;
    height: 8px;
    margin: 0px 2px;
}
QScrollBar::handle:horizontal {
    background: #273145;
    border-radius: 4px;
    min-width: 28px;
}
QSplitter::handle {
    background-color: transparent;
}
QSplitter::handle:horizontal {
    width: 8px;
}
QSplitter::handle:vertical {
    height: 8px;
}
QSplitter::handle:hover {
    background-color: #1E293B;
    border-radius: 3px;
}
QPushButton#NavBtn {
    background: transparent;
    border: none;
    border-left: 3px solid transparent;
    border-radius: 7px;
    text-align: left;
    padding: 9px 12px;
    color: #94A3B8;
    font-size: 13px;
    font-weight: 600;
}
QPushButton#NavBtn:hover {
    background-color: #161C28;
    color: #E2E8F0;
}
QPushButton#NavBtn:checked {
    background-color: #192233;
    border-left: 3px solid #3B82F6;
    color: #F8FAFC;
}
/* Tier 3: Calm Studio Secondary Buttons */
QPushButton {
    background-color: #1A2130;
    border: 1px solid #2A3448;
    border-radius: 7px;
    padding: 6px 12px;
    color: #E2E8F0;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #232C3F;
    border-color: #3B4963;
}
QPushButton:pressed {
    background-color: #161C29;
}
QPushButton:disabled {
    background-color: #121722;
    color: #5B6B82;
    border-color: #1E2636;
}
/* Tier 1: Single Primary CTA per screen */
QPushButton#PrimaryBtn {
    background-color: #2563EB;
    border: 1px solid #3B82F6;
    border-radius: 8px;
    color: #FFFFFF;
    padding: 8px 16px;
    font-size: 13.5px;
    font-weight: 700;
}
QPushButton#PrimaryBtn:hover {
    background-color: #3B82F6;
    border-color: #60A5FA;
}
QPushButton#PrimaryBtn:pressed {
    background-color: #1D4ED8;
}
QPushButton#PrimaryBtn:disabled {
    background-color: #1B315E;
    border-color: #2B4A87;
    color: #93C5FD;
}
/* Contextual Positive / Copy Action (subtle emerald outline, NEVER screaming neon) */
QPushButton#SuccessBtn, QPushButton#CopyAccentBtn {
    background-color: rgba(16, 185, 129, 0.13);
    border: 1px solid #059669;
    border-radius: 7px;
    color: #34D399;
    padding: 6px 12px;
    font-weight: 600;
}
QPushButton#SuccessBtn:hover, QPushButton#CopyAccentBtn:hover {
    background-color: rgba(16, 185, 129, 0.24);
    border-color: #10B981;
    color: #6EE7B7;
}
QPushButton#SuccessBtn:disabled, QPushButton#CopyAccentBtn:disabled {
    background-color: #121722;
    border-color: #1E2636;
    color: #5B6B82;
}
QPushButton#CopiedBtn {
    background-color: rgba(16, 185, 129, 0.20);
    border: 1px solid #10B981;
    border-radius: 7px;
    color: #6EE7B7;
    padding: 6px 10px;
    font-weight: 700;
}
/* Tier 4: Ghost Danger — calm outline at rest, fills red ONLY on hover */
QPushButton#DangerBtn {
    background-color: rgba(239, 68, 68, 0.08);
    border: 1px solid #5C2127;
    border-radius: 7px;
    color: #F87171;
    padding: 6px 12px;
}
QPushButton#DangerBtn:hover {
    background-color: #DC2626;
    border-color: #EF4444;
    color: #FFFFFF;
}
QPushButton#DangerBtn:disabled {
    background-color: #121722;
    border-color: #1D2432;
    color: #475569;
}
/* Tier 2: Segmented Control Pills (distinct from Primary CTA!) */
QPushButton#PillBtn {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 6px 10px;
    color: #94A3B8;
    font-weight: 600;
}
QPushButton#PillBtn:hover {
    color: #E2E8F0;
    background-color: #151C28;
}
QPushButton#PillBtn:checked {
    background-color: #1E293B;
    border: 1px solid #3B82F6;
    color: #DBEAFE;
}
QPushButton#PillBtn:disabled {
    color: #475569;
}
/* Preset Chips + Ghost Utility Buttons */
QPushButton#QuickPct {
    background-color: #10151F;
    border: 1px solid #232C3E;
    border-radius: 6px;
    padding: 4px 9px;
    color: #94A3B8;
    font-size: 12px;
    font-weight: 600;
}
QPushButton#QuickPct:hover {
    background-color: #1B2436;
    color: #E2E8F0;
    border-color: #384763;
}
QPushButton#QuickPct[active="true"] {
    background-color: #1E293B;
    border: 1px solid #3B82F6;
    color: #93C5FD;
}
QPushButton#GhostLinkBtn {
    background: transparent;
    border: 1px solid #263145;
    border-radius: 6px;
    padding: 4px 10px;
    color: #93C5FD;
    font-size: 12px;
    font-weight: 600;
}
QPushButton#GhostLinkBtn:hover {
    background-color: #172133;
    border-color: #3B82F6;
    color: #DBEAFE;
}
QLineEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #0D1117;
    border: 1px solid #232B3B;
    border-radius: 7px;
    padding: 6px 10px;
    min-height: 20px;
    color: #F1F5F9;
}
QLineEdit:hover, QPlainTextEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {
    border-color: #334155;
}
QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1.5px solid #3B82F6;
}
QComboBox:disabled {
    background-color: #10141C;
    color: #475569;
}
QComboBox QAbstractItemView {
    background-color: #111621;
    border: 1px solid #2A3548;
    selection-background-color: #1E3A8A;
    color: #F1F5F9;
    padding: 4px;
}
QTableWidget {
    background-color: #0E121A;
    border: 1px solid #1F2737;
    border-radius: 8px;
    gridline-color: #171E2B;
    selection-background-color: #1E3A8A;
}
QHeaderView::section {
    background-color: #131924;
    color: #94A3B8;
    padding: 6px 8px;
    border: none;
    border-bottom: 1px solid #202838;
    font-weight: 600;
    font-size: 12px;
}
QProgressBar {
    border: none;
    border-radius: 3px;
    background-color: #182030;
    height: 6px;
    text-align: center;
}
QProgressBar::chunk {
    background-color: #3B82F6;
    border-radius: 3px;
}
QTextEdit#LogView {
    background-color: #0D1118;
    border: 1px solid #1E2534;
    border-radius: 8px;
    font-family: "Cascadia Mono", Consolas, monospace;
    font-size: 12px;
}
"""


def _make_card() -> tuple[QFrame, QVBoxLayout]:
    card = QFrame()
    card.setObjectName("Card")
    lay = QVBoxLayout(card)
    lay.setContentsMargins(16, 14, 16, 14)
    lay.setSpacing(10)
    return card, lay


def _make_segment_track() -> tuple[QFrame, QHBoxLayout]:
    track = QFrame()
    track.setObjectName("SegmentTrack")
    lay = QHBoxLayout(track)
    lay.setContentsMargins(3, 3, 3, 3)
    lay.setSpacing(4)
    return track, lay


class _ClickableLabel(QLabel):
    clicked = Signal()

    def mousePressEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(ev)


def _make_wrapped_checkbox(chk: QCheckBox, text: str, hint: str = "") -> QWidget:
    """Pair a compact QCheckBox indicator with a word-wrapped clickable QLabel (prevents horizontal overflow!)."""
    chk.setText("")
    chk.setFixedWidth(24)
    box = QWidget()
    box.setObjectName("TransparentBox")
    row = QHBoxLayout(box)
    row.setContentsMargins(0, 2, 0, 2)
    row.setSpacing(8)
    row.addWidget(chk, 0, Qt.AlignmentFlag.AlignTop)

    txt_col = QVBoxLayout()
    txt_col.setContentsMargins(0, 0, 0, 0)
    txt_col.setSpacing(2)
    lbl_main = _ClickableLabel(text)
    lbl_main.setObjectName("FieldLabel")
    lbl_main.setWordWrap(True)
    lbl_main.setCursor(Qt.CursorShape.PointingHandCursor)
    lbl_main.clicked.connect(lambda: chk.toggle() if chk.isEnabled() else None)
    txt_col.addWidget(lbl_main)
    if hint:
        lbl_h = _ClickableLabel(hint)
        lbl_h.setObjectName("SubtleHint")
        lbl_h.setWordWrap(True)
        lbl_h.setCursor(Qt.CursorShape.PointingHandCursor)
        lbl_h.clicked.connect(lambda: chk.toggle() if chk.isEnabled() else None)
        txt_col.addWidget(lbl_h)
    row.addLayout(txt_col, 1)
    return box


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


class ChannelAvatarBatchWorker(QThread):
    avatar_ready = Signal(str, str, str, str)  # jid, platform, channel_name, avatar_path

    def __init__(self, items: list[tuple[str, str]]):
        super().__init__()
        self._items = list(items)

    def run(self):
        from concurrent.futures import ThreadPoolExecutor, as_completed

        if not self._items:
            return
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = {
                pool.submit(fetch_channel_info_and_avatar, url): jid
                for jid, url in self._items
            }
            for fut in as_completed(futs):
                jid = futs[fut]
                try:
                    info = fut.result() or {}
                    self.avatar_ready.emit(
                        jid,
                        str(info.get("platform") or ""),
                        str(info.get("channel_name") or ""),
                        str(info.get("avatar_path") or ""),
                    )
                except Exception:
                    pass


def _make_circular_avatar_pixmap(
    avatar_path: str = "",
    size: int = 36,
    platform: str = "local",
    channel_name: str = "",
) -> QPixmap:
    """Render a crisp circular channel avatar with subtle border and YT/TikTok platform badge."""
    out = QPixmap(size, size)
    out.fill(Qt.GlobalColor.transparent)
    p = QPainter(out)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

    pad = 1
    d = size - pad * 2
    clip = QPainterPath()
    clip.addEllipse(pad, pad, d, d)

    drawn_img = False
    if avatar_path and os.path.isfile(avatar_path):
        src_pm = QPixmap(avatar_path)
        if not src_pm.isNull():
            w, h = src_pm.width(), src_pm.height()
            side = min(w, h)
            cropped = src_pm.copy((w - side) // 2, (h - side) // 2, side, side).scaled(
                d, d, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            p.save()
            p.setClipPath(clip)
            p.drawPixmap(pad, pad, cropped)
            p.restore()
            drawn_img = True

    if not drawn_img:
        bg_hex = {"youtube": "#3B1822", "tiktok": "#102A33"}.get(platform, "#1E293B")
        p.fillPath(clip, QColor(bg_hex))
        p.setPen(QColor("#E2E8F0"))
        f = QFont("Segoe UI", 9, QFont.Weight.Bold)
        p.setFont(f)
        ch_clean = (channel_name or "").strip().lstrip("@")
        initials = (ch_clean[:2].upper() if ch_clean else {"youtube": "YT", "tiktok": "TT"}.get(platform, "▶"))
        p.drawText(out.rect(), Qt.AlignmentFlag.AlignCenter, initials)

    # Subtle outer ring
    p.setPen(QPen(QColor("#334155"), 1.2))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawEllipse(pad, pad, d, d)

    # Tiny platform indicator dot at bottom-right (red=YouTube, cyan=TikTok)
    badge_hex = {"youtube": "#EF4444", "tiktok": "#22D3EE"}.get(platform)
    if badge_hex:
        bd = 10
        bx = size - bd - 1
        by = size - bd - 1
        p.setPen(QPen(QColor("#0F172A"), 1.5))
        p.setBrush(QColor(badge_hex))
        p.drawEllipse(bx, by, bd, bd)

    p.end()
    return out


class VoicePreviewWorker(QThread):
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(self, voice_id: str, locale: str, provider: str = "capcut", gptsovits_url: str = ""):
        super().__init__()
        self.voice_id = voice_id
        self.locale = locale
        self.provider = (provider or "capcut").strip().lower()
        self.gptsovits_url = (gptsovits_url or "").strip()

    def run(self):
        try:
            if self.provider == "gptsovits":
                sample = "Hey everyone! This is your custom trained voice running locally on ReviewVideo Pro."
                out_wav = Path(tempfile.gettempdir()) / "reviewvideo_gptsovits_preview.wav"
            else:
                sample = (
                    "Xin chào! Đây là giọng đọc CapCut của ReviewVideo Pro."
                    if self.locale.lower().startswith("vi")
                    else "Hey everyone! This is a CapCut voice preview from ReviewVideo Pro."
                )
                out_wav = Path(tempfile.gettempdir()) / "reviewvideo_capcut_preview.wav"
            ve = VoiceEngine(
                voice_id=self.voice_id,
                provider=self.provider,
                rate=1.0,
                gptsovits_url=self.gptsovits_url,
            )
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

    def __init__(self, jobs: list[dict[str, Any]] | None = None, queue_obj: JobQueue | None = None):
        super().__init__()
        import threading

        self.jobs = list(jobs or [])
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

    def _claim_next_job(self) -> tuple[dict[str, Any] | None, int]:
        """Dynamically pull the next `pending` job so newly queued items auto-render without pressing Start again!"""
        if self.queue_obj is not None:
            job = self.queue_obj.claim_next_pending()
            if not job:
                return None, 0
            rem = sum(1 for j in self.queue_obj.snapshot() if str(j.get("status") or "") == "pending")
            return job, rem
        if self.jobs:
            job = self.jobs.pop(0)
            return job, len(self.jobs)
        return None, 0

    def run(self):
        from core import cancel_manager

        cancel_manager.reset_cancel()
        done_cnt = 0
        fail_cnt = 0
        idx = 0
        while True:
            if self._stop:
                self.log_msg.emit("⏹ Đã dừng theo yêu cầu.", logging.WARNING)
                break
            job, rem_pending = self._claim_next_job()
            if not job:
                break
            idx += 1
            total = max(idx, idx + rem_pending)
            src = job["source"]
            snap = job.get("config_snapshot") or {}
            jid = job.get("id", "")
            self.progress.emit(int(((idx - 1) / total) * 100), f"Đang xử lý ({idx}/{total}): {src[:56]}")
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
                agy_pref = str(live_cfg.get("agy_preferred_model") or snap.get("agy_preferred_model") or "auto:hydrogen").strip()
                if ai_backend == "agy" and agy_pref:
                    os.environ["AGY_MODEL"] = agy_pref
                else:
                    os.environ.pop("AGY_MODEL", None)
                pipe = ReviewPipeline(ai_backend=ai_backend)
                from review_engine.ai_preflight import preflight_ai_route_for_job

                preflight_ai_route_for_job(
                    pipe,
                    ai_backend,
                    lambda _msg: self.log_msg.emit(str(_msg), logging.INFO),
                    force=True,
                )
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

                work_mode = str(snap.get("work_mode") or "review").strip().lower()
                if work_mode == "condense":
                    condense_kwargs = dict(
                        form_name="basic_preview_16x9",
                        duration_percent=float(snap.get("duration_percent", 50)),
                        subtitle_mode=str(snap.get("condense_subtitle_mode") or "original"),
                        country_locale=snap.get("country_locale") or "en-US",
                        output_mode=snap.get("output_mode") or "render_form",
                        capcut_export_style="multi_track",
                        capcut_drafts_dir=snap.get("capcut_drafts_dir") or "",
                        skip_master_mp4=bool(snap.get("skip_master_mp4", False)),
                        final_speed=float(snap.get("final_speed", 1.0)),
                        final_volume_pct=float(snap.get("final_volume_pct", 100.0)),
                        frame_transform=snap.get("frame_transform") if pause_for_frame else None,
                        random_mirror=bool(snap.get("random_mirror", False)),
                        max_quality_ai=bool(live_cfg.get("max_quality_ai", snap.get("max_quality_ai", False))),
                        split_parts=int(snap.get("split_parts") or 0),
                        on_media_ready=_on_media_ready,
                    )
                    if len(sources_list) >= 2:
                        res = pipe.run_condense_multi(sources=sources_list, **condense_kwargs)
                    else:
                        res = pipe.run_condense_full(source=sources_list[0], **condense_kwargs)
                elif work_mode == "documentary":
                    res = pipe.run_documentary_full(
                        source=sources_list[0],
                        form_name="basic_preview_16x9",
                        voice_id=snap.get("voice_id") or "",
                        voice_provider=str(snap.get("voice_provider") or "capcut").strip().lower(),
                        voice_rate=1.0,
                        duration_percent=float(snap.get("duration_percent", 25)),
                        country_locale=snap.get("country_locale") or "en-US",
                        auto_voice_by_ai=bool(snap.get("auto_voice_by_ai", True)),
                        output_mode=snap.get("output_mode") or "capcut_draft",
                        capcut_export_style="multi_track",
                        capcut_drafts_dir=snap.get("capcut_drafts_dir") or "",
                        skip_master_mp4=bool(snap.get("skip_master_mp4", True)),
                        final_speed=float(snap.get("final_speed", 1.15)),
                        final_volume_pct=float(snap.get("final_volume_pct", 100.0)),
                        frame_transform=snap.get("frame_transform") if pause_for_frame else None,
                        random_mirror=bool(snap.get("random_mirror", False)),
                        max_quality_ai=bool(live_cfg.get("max_quality_ai", snap.get("max_quality_ai", False))),
                        split_parts=int(snap.get("split_parts") or 0),
                        on_media_ready=_on_media_ready,
                    )
                else:
                    common_kwargs = dict(
                        form_name="basic_preview_16x9",
                        voice_id=snap.get("voice_id") or "",
                        voice_provider=str(snap.get("voice_provider") or "capcut").strip().lower(),
                        voice_rate=1.0,
                        duration_percent=float(snap.get("duration_percent", 15)),
                        hook_placement=snap.get("hook_placement") or "start_and_middle",
                        country_locale=snap.get("country_locale") or "en-US",
                        auto_voice_by_ai=bool(snap.get("auto_voice_by_ai", True)),
                        unique_variant=True,
                        output_mode=snap.get("output_mode") or "render_form",
                        capcut_export_style="multi_track",
                        capcut_drafts_dir=snap.get("capcut_drafts_dir") or "",
                        skip_master_mp4=bool(snap.get("skip_master_mp4", False)),
                        final_speed=float(snap.get("final_speed", 1.0)),
                        final_volume_pct=float(snap.get("final_volume_pct", 100.0)),
                        keep_original_audio=bool(snap.get("keep_original_audio", False)),
                        original_audio_volume_pct=float(snap.get("original_audio_volume_pct", 15.0)),
                        frame_transform=snap.get("frame_transform") if pause_for_frame else None,
                        random_mirror=bool(snap.get("random_mirror", False)),
                        max_quality_ai=bool(live_cfg.get("max_quality_ai", snap.get("max_quality_ai", False))),
                        split_parts=int(snap.get("split_parts") or 0),
                        on_media_ready=_on_media_ready,
                    )
                    if len(sources_list) >= 2:
                        res = pipe.run_multi_source_full(sources=sources_list, **common_kwargs)
                    else:
                        res = pipe.run_full(source=sources_list[0], **common_kwargs)
                done_cnt += 1
                if self.queue_obj and jid:
                    self.queue_obj.update(
                        jid,
                        status="done",
                        output_path=res.get("output_mp4") or res.get("capcut_draft_path", ""),
                        result_title=str(res.get("title") or ""),
                        result_hashtags=list(res.get("hashtags") or []),
                        result_caption=str(res.get("tiktok_caption") or res.get("title") or ""),
                    )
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
            rem_after = (
                sum(1 for j in self.queue_obj.snapshot() if str(j.get("status") or "") == "pending")
                if self.queue_obj is not None
                else len(self.jobs)
            )
            tot_after = max(idx, idx + rem_after)
            self.progress.emit(int((idx / tot_after) * 100), f"Hoàn tất {idx}/{tot_after}")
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
            ok, msg = cloud_sync.mark_current_cookie_dead_and_rotate(include_api_keys=True)
            res = {"ok": ok, "message": f"Đã đổi sang cookie của {msg}" if ok else msg, "error": "" if ok else msg}
        else:
            res = cloud_sync.pull_cloud_state(
                url=self.url,
                secret=self.secret,
                force_overwrite_cookie=self.force_cookie,
                include_api_keys=True,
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


class AiPreflightWorker(QThread):
    finished_preflight = Signal(dict, object, object)
    failed_preflight = Signal(str)

    def __init__(self, force: bool = False, only_provider: str = ""):
        super().__init__()
        self.force = bool(force)
        self.only_provider = str(only_provider or "").strip().lower()

    def run(self):
        try:
            from core.config_manager import load_config
            from review_engine.ai_preflight import cached_results, plan_routes, probe_all, probe_provider

            cfg = load_config()
            if self.only_provider:
                one = probe_provider(self.only_provider, cfg=cfg, force=True)
                merged = cached_results(cfg)
                merged[self.only_provider] = one
                self.finished_preflight.emit(merged, None, one)
                return
            results = probe_all(cfg=cfg, force=self.force)
            session = plan_routes(cfg=cfg, results=results)
            self.finished_preflight.emit(results, session, None)
        except Exception as exc:
            self.failed_preflight.emit(str(exc))


class _AsyncTaskWorker(QThread):
    """Generic background QThread so NO GUI button ever freezes or lags the main Qt event loop."""

    done = Signal(object, str)  # (result, error_str)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self._fn = fn

    def run(self) -> None:
        try:
            res = self._fn()
            self.done.emit(res, "")
        except Exception as exc:
            self.done.emit(None, str(exc))



class AddApiDialog(QDialog):
    """Test and save the exact credentials entered here without changing the active AI."""

    def __init__(self, parent, sheet_id: str, gid: str, current: dict | None = None,
                 *, keep_one_of: set[str] | None = None):
        super().__init__(parent)
        self.setWindowTitle("Cập nhật model" if current else "Thêm API")
        self.setMinimumWidth(530)
        self.current = current
        self.keep_one_of = keep_one_of
        self.local_models = ""
        self.sheet_id, self.gid = sheet_id, gid
        self.saved_entry: dict[str, Any] | None = None
        self._busy = False
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.fields = {}
        for key, label, example in (
            ("name", "Tên", "Tên hiển thị trong danh sách AI"),
            ("api", "API Key", "Dán khóa API"),
            ("url", "Web URL", "https://api.example.com/v1"),
            ("model", "Model", "Nhập nhiều model cách nhau bằng dấu phẩy"),
        ):
            field = QLineEdit()
            field.setPlaceholderText(example)
            if key == "api":
                field.setEchoMode(QLineEdit.EchoMode.Password)
            if current and key != "model":
                field.setText(current[key])
                field.setReadOnly(True)
            self.fields[key] = field
            form.addRow(label, field)
        layout.addLayout(form)
        bar = QHBoxLayout()
        self.fetch_btn = QPushButton("Lấy danh sách model")
        self.fetch_btn.setAutoDefault(False)
        self.fetch_btn.clicked.connect(self._fetch_models)
        self.counter = QLabel()
        bar.addWidget(self.fetch_btn)
        bar.addStretch()
        bar.addWidget(self.counter)
        layout.addLayout(bar)
        self.models = QListWidget()
        self.models.setMinimumHeight(125)
        self.models.setMaximumHeight(260)
        self.models.itemChanged.connect(self._checked_models_changed)
        self.fields["model"].textChanged.connect(self._sync_checks)
        for key in ("api", "url"):
            self.fields[key].textChanged.connect(self._reset_catalog)
        layout.addWidget(self.models)
        if current:
            if self.keep_one_of is None:
                self.keep_one_of = {current["model"]}
            original = source_row(current)
            names = [r["model"] for r in parent._api_pool_records if source_row(r) == original]
            self.fields["model"].setText(", ".join(names))
        self._reset_catalog()
        hint = ("Tích model cần dùng hoặc nhập tay. Test chỉ gọi model đầu tiên trong ô Model."
                + (" Lưu trên máy giữ nguyên các model trên Sheet." if current else ""))
        self.status = QLabel(hint)
        for field in self.fields.values():
            field.textChanged.connect(lambda _: self.status.setText(hint))
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        actions = QHBoxLayout()
        self.test_btn = QPushButton("Test model đầu")
        self.save_btn = QPushButton("Lưu lên Sheet")
        self.save_btn.setProperty("class", "btn-primary")
        cancel = QPushButton("Hủy")
        for button in (self.test_btn, self.save_btn, cancel):
            button.setAutoDefault(False)
        self.test_btn.clicked.connect(lambda: self._submit(save=False))
        self.save_btn.clicked.connect(lambda: self._submit(save=True))
        cancel.clicked.connect(self.reject)
        actions.addWidget(self.test_btn)
        actions.addStretch()
        actions.addWidget(cancel)
        if current:
            self.local_btn = QPushButton("Lưu trên máy")
            self.local_btn.setAutoDefault(False)
            self.local_btn.clicked.connect(lambda: self._submit(save=True, local=True))
            actions.addWidget(self.local_btn)
        actions.addWidget(self.save_btn)
        layout.addLayout(actions)

    def _reset_catalog(self) -> None:
        self._show_models([])

    def _show_models(self, available: list[str]) -> None:
        selected = model_names(self.fields["model"].text())
        self.models.blockSignals(True)
        try:
            self.models.clear()
            for name in dict.fromkeys([*selected, *available]):
                item = QListWidgetItem(name, self.models)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked if name in selected else Qt.CheckState.Unchecked)
                if available and name not in available:
                    item.setToolTip("Đã lưu trước đó. Web không trả về model này trong lần tải vừa rồi.")
        finally:
            self.models.blockSignals(False)
        self.models.setVisible(bool(self.models.count()))
        self._sync_checks()

    def _sync_checks(self) -> None:
        selected = set(model_names(self.fields["model"].text()))
        self.counter.setText(f"Đã chọn {len(selected)} model")
        self.models.blockSignals(True)
        try:
            for i in range(self.models.count()):
                item = self.models.item(i)
                item.setCheckState(Qt.CheckState.Checked if item.text() in selected else Qt.CheckState.Unchecked)
        finally:
            self.models.blockSignals(False)

    def _checked_models_changed(self, item) -> None:
        names = model_names(self.fields["model"].text())
        if item.checkState() == Qt.CheckState.Checked:
            names.append(item.text())
        else:
            names = [name for name in names if name != item.text()]
        self.fields["model"].setText(", ".join(dict.fromkeys(names)))

    def _fetch_models(self) -> None:
        from review_engine.api_transport import fetch_api_models

        url, key = (self.fields[k].text().strip() for k in ("url", "api"))
        if not url or not key:
            self.status.setText("Điền API Key và Web URL trước khi lấy danh sách.")
            return
        self._busy = True
        self.setEnabled(False)
        self.status.setText("Đang lấy danh sách model…")

        def done(names, error):
            self._busy = False
            self.setEnabled(True)
            if error:
                self.status.setText("⚠️ " + error.replace(key, "***"))
                return
            self._show_models(names)
            self.status.setText(f"Web trả về {len(names)} model. Tích model cần dùng rồi bấm Lưu.")

        self.parent()._run_async(lambda: fetch_api_models(url, key), done)

    def reject(self) -> None:
        if not self._busy:
            super().reject()

    def _submit(self, save: bool, local: bool = False) -> None:
        raw = {key: edit.text().strip() for key, edit in self.fields.items()}
        try:
            entry = normalize_api_pool_entry(raw)
        except ValueError as exc:
            self.status.setText(f"⚠️ {exc}")
            return

        names = model_names(entry["model"])
        if save and self.keep_one_of and self.keep_one_of.isdisjoint(names):
            self.status.setText("Hãy giữ lại ít nhất một model hiện có để duy trì lựa chọn này.")
            return
        if local:
            original = model_names(source_row(self.current)["model"])
            if not set(original).issubset(names):
                self.status.setText("Lưu trên máy chỉ thêm model riêng. Để bỏ model chung, chọn Lưu lên Sheet.")
                return
            self.local_models = entry["model"]
            self.accept()
            return
        self._busy = True
        self.setEnabled(False)
        self.status.setText("Đang lưu lên Google Sheet…" if save else "Đang kiểm tra API…")

        def _job():
            if save:
                if self.current:
                    return update_api_models(self.current, entry["model"], sheet_id=self.sheet_id, gid=self.gid)
                return add_api_pool_entry(entry, sheet_id=self.sheet_id, gid=self.gid)
            from review_engine.api_transport import test_api_entry

            test_api_entry({**entry, "model": names[0]})

        def _done(result, err):
            self._busy = False
            self.setEnabled(True)
            if err:
                self.status.setText("⚠️ " + err.replace(entry["api"], "***"))
            elif save:
                self.saved_entry = result
                self.accept()
            else:
                self.status.setText(f"✅ {names[0]} đã phản hồi.")

        self.parent()._run_async(_job, _done)



class CustomApiDialog(QDialog):
    """Simple dialog: only Base URL + API Key + Model."""

    def __init__(self, parent=None, data: dict[str, Any] | None = None):
        super().__init__(parent)
        data = data or {}
        self._result: dict[str, Any] = {}
        self.setWindowTitle("Sửa API tùy chỉnh" if data else "Thêm API tùy chỉnh")
        self.setMinimumWidth(540)

        v = QVBoxLayout(self)
        v.setContentsMargins(18, 16, 18, 14)
        v.setSpacing(10)

        hint = _lbl(
            "Chỉ cần URL + API Key + Model. Hỗ trợ API chuẩn OpenAI "
            "(chat/completions hoặc responses), dùng được cho cả TEXT và ảnh (nếu model hỗ trợ Vision).",
            "SubtleHint",
        )
        hint.setWordWrap(True)
        v.addWidget(hint)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)

        grid.addWidget(QLabel("URL API:"), 0, 0)
        self.edt_url = QLineEdit(str(data.get("base_url") or ""))
        self.edt_url.setPlaceholderText("https://api.example.com/v1")
        grid.addWidget(self.edt_url, 0, 1)

        grid.addWidget(QLabel("API Key:"), 1, 0)
        self.edt_key = QLineEdit(str(data.get("api_key") or ""))
        self.edt_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.edt_key.setPlaceholderText("sk-... (có thể để trống với API local)")
        grid.addWidget(self.edt_key, 1, 1)

        grid.addWidget(QLabel("Model:"), 2, 0)
        self.edt_model = QLineEdit(str(data.get("model") or ""))
        self.edt_model.setPlaceholderText("gpt-4o-mini / claude-sonnet-4-5 / gemini-2.5-flash...")
        grid.addWidget(self.edt_model, 2, 1)
        grid.setColumnStretch(1, 1)
        v.addLayout(grid)

        row = QHBoxLayout()
        row.addStretch()
        btn_cancel = QPushButton("Hủy")
        btn_cancel.clicked.connect(self.reject)
        btn_ok = QPushButton("Lưu API")
        btn_ok.setObjectName("PrimaryBtn")
        btn_ok.clicked.connect(self._on_ok)
        row.addWidget(btn_cancel)
        row.addWidget(btn_ok)
        v.addLayout(row)

    def _on_ok(self):
        url = self.edt_url.text().strip()
        model = self.edt_model.text().strip()
        if not url:
            QMessageBox.warning(self, "Thiếu URL", "Hãy nhập URL API (ví dụ: https://api.example.com/v1).")
            return
        if not url.lower().startswith(("http://", "https://")):
            url = "https://" + url
        if not model:
            QMessageBox.warning(self, "Thiếu Model", "Hãy nhập tên Model.")
            return
        self._result = {
            "base_url": url.rstrip("/"),
            "api_key": self.edt_key.text().strip(),
            "model": model,
        }
        self.accept()

    def values(self) -> dict[str, Any]:
        return dict(self._result)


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
        self.ai_preflight_worker: AiPreflightWorker | None = None
        self._ai_preflight_workers: list[AiPreflightWorker] = []
        self._ai_probe_seq: int = 0
        self._bg_workers: list[_AsyncTaskWorker] = []
        self._api_pool_records: list[dict[str, Any]] = []
        self._api_groups: dict[str, list[dict[str, Any]]] = {}

        self.setWindowTitle("ReviewVideo Pro")
        self._win32_hicons: list[int] = []
        studio_icon = _load_studio_qicon()
        if not studio_icon.isNull():
            self.setWindowIcon(studio_icon)
        self.resize(1300, 800)
        self.setMinimumSize(1100, 680)
        chk_ico = (PROJECT_ROOT / "assets" / "check_white.png").resolve().as_posix()
        self.setStyleSheet(MODERN_QSS.replace("__CHECK_ICON_PATH__", chk_ico))

        self._build_ui()
        self._setup_logging()
        self._on_country_changed()
        self._refresh_cookie_status_label()
        self._refresh_queue_table()
        if AntigravityProcessor.executable():
            self._refresh_agy_quota()
        self._api_bootstrap_after_cloud = can_use_legacy_api_pool(self.cfg)
        cloud_started = self._run_cloud_sync(mode="pull", silent=True)
        if not self._api_bootstrap_after_cloud or not cloud_started:
            self._api_bootstrap_after_cloud = False
            self._sync_api_pool_from_sheet(silent=True)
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
            color = "#F87171"
            if getattr(self, "_log_collapsed", False):
                self._toggle_log_panel(force_expand=True)
        elif level >= logging.WARNING or "⚠" in msg:
            color = "#FBBF24"
        elif "✅" in msg or "HOÀN TẤT" in msg:
            color = "#34D399"
        else:
            color = "#CBD5E1"
        self._advance_stepper_from_text(msg)
        self.log_view.append(f'<span style="color:{color};">{esc}</span>')

    # ------------------------------------------------------------------ SHELL + SIDEBAR
    def _build_ui(self):
        from core import update_manager as _um

        self._copied_titles_session: set[str] = set()
        self._copied_captions_session: set[str] = set()
        self._checked_job_ids: set[str] = set()
        self._avatar_fetched_ids: set[str] = set()
        self._avatar_lbl_refs: dict[str, QLabel] = {}
        self._avatar_workers: list[ChannelAvatarBatchWorker] = []
        self._manual_stopped: bool = False
        self._log_collapsed: bool = False

        central = QWidget()
        self.setCentralWidget(central)
        outer = QHBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Sidebar (208px Calm Studio Rail + Live Studio Status Card)
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(208)
        sb = QVBoxLayout(sidebar)
        sb.setContentsMargins(12, 16, 12, 14)
        sb.setSpacing(6)

        brand_row = QHBoxLayout()
        brand_row.setContentsMargins(2, 0, 2, 0)
        brand_row.setSpacing(8)
        logo_png = PROJECT_ROOT / "assets" / "app_icon.png"
        if logo_png.is_file():
            pm_logo = QPixmap(str(logo_png))
            if not pm_logo.isNull():
                lbl_logo = QLabel()
                lbl_logo.setFixedSize(26, 26)
                lbl_logo.setPixmap(
                    pm_logo.scaled(26, 26, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                )
                brand_row.addWidget(lbl_logo)
        brand = QLabel("ReviewVideo Pro")
        brand.setStyleSheet("color: #F8FAFC; font-size: 13.5px; font-weight: 700;")
        brand_row.addWidget(brand)
        brand_row.addStretch()
        sb.addLayout(brand_row)

        sub_brand = QLabel(f"AI Video Studio  •  v{_um.current_version()}")
        sub_brand.setStyleSheet("color: #8B98AD; font-size: 11.5px; padding: 0 4px 10px 4px;")
        sb.addWidget(sub_brand)

        self.nav_grp = QButtonGroup(self)
        self.nav_grp.setExclusive(True)

        self.btn_nav_work = QPushButton("▶   Không Gian Chạy")
        self.btn_nav_work.setObjectName("NavBtn")
        self.btn_nav_work.setCheckable(True)
        self.btn_nav_work.setChecked(True)

        self.btn_nav_cfg = QPushButton("◈   Cấu Hình Video")
        self.btn_nav_cfg.setObjectName("NavBtn")
        self.btn_nav_cfg.setCheckable(True)

        self.btn_nav_set = QPushButton("⚙   Cài Đặt Hệ Thống")
        self.btn_nav_set.setObjectName("NavBtn")
        self.btn_nav_set.setCheckable(True)

        self.nav_grp.addButton(self.btn_nav_work, 0)
        self.nav_grp.addButton(self.btn_nav_cfg, 1)
        self.nav_grp.addButton(self.btn_nav_set, 2)
        sb.addWidget(self.btn_nav_work)
        sb.addWidget(self.btn_nav_cfg)
        sb.addWidget(self.btn_nav_set)
        sb.addStretch()

        # Unified Studio Status Card (replaces scattered hardcoded status lines!)
        status_card = QFrame()
        status_card.setObjectName("StudioStatusCard")
        sc_lay = QVBoxLayout(status_card)
        sc_lay.setContentsMargins(10, 9, 10, 9)
        sc_lay.setSpacing(4)

        sc_hdr = QLabel("TRẠNG THÁI STUDIO")
        sc_hdr.setStyleSheet("color: #64748B; font-size: 10.5px; font-weight: 700; letter-spacing: 0.5px;")
        sc_lay.addWidget(sc_hdr)

        hw = hardware_manager.get_hardware_profile()
        agy_ok = bool(AntigravityProcessor.executable())
        self.lbl_sb_agy = QLabel("● AI: Đang nạp...")
        self.lbl_sb_agy.setWordWrap(True)
        self.lbl_sb_agy.setStyleSheet(f"color: {'#34D399' if agy_ok else '#F87171'}; font-size: 11.5px; font-weight: 600;")
        s_gpu = QLabel(f"● GPU: {hw.get('encoder', 'libx264')}")
        s_gpu.setStyleSheet("color: #93C5FD; font-size: 11.5px;")
        self.lbl_sb_quota = QLabel("● Quota: đang kiểm tra...")
        self.lbl_sb_quota.setWordWrap(True)
        self.lbl_sb_quota.setStyleSheet("color: #94A3B8; font-size: 11px;")

        sc_lay.addWidget(self.lbl_sb_agy)
        sc_lay.addWidget(s_gpu)
        sc_lay.addWidget(self.lbl_sb_quota)
        sb.addWidget(status_card)

        self.btn_check_update = QPushButton("↻  Kiểm tra cập nhật")
        self.btn_check_update.clicked.connect(lambda: self._check_github_update(silent=False))
        sb.addWidget(self.btn_check_update)

        btn_out_dir = QPushButton("▤  Mở Thư Mục Output")
        btn_out_dir.clicked.connect(lambda: os.startfile(str(OUTPUT_DIR)) if OUTPUT_DIR.exists() else None)
        sb.addWidget(btn_out_dir)

        # Stacked Pages (0: Workspace | 1: Video Config | 2: Settings)
        self.pages = QStackedWidget()
        self.pages.addWidget(self._build_work_page())
        self.pages.addWidget(self._build_video_config_page())
        self.pages.addWidget(self._build_settings_page())
        self.nav_grp.idClicked.connect(self.pages.setCurrentIndex)
        self._sync_work_mode_ui(initial=True)

        outer.addWidget(sidebar)
        outer.addWidget(self.pages, 1)

        # Productivity keyboard shortcuts (Sol + Carbon consensus)
        QShortcut(QKeySequence("Ctrl+Return"), self, activated=self._run_immediate)
        QShortcut(QKeySequence("Ctrl+Shift+Return"), self, activated=self._add_to_queue)
        QShortcut(QKeySequence("Ctrl+Shift+C"), self, activated=self._copy_latest_tiktok_caption)
        QTimer.singleShot(120, self._restore_workspace_splitters)

    # ------------------------------------------------------------------ PAGE 1: STUDIO WORKSPACE
    def _build_work_page(self) -> QWidget:
        page = QWidget()
        root_lay = QVBoxLayout(page)
        root_lay.setContentsMargins(16, 14, 16, 14)
        root_lay.setSpacing(10)

        # Top Workspace Status Strip (replaces cramped 2-line blue box inside Input Card!)
        top_strip = QFrame()
        top_strip.setObjectName("TopStatusStrip")
        ts_lay = QHBoxLayout(top_strip)
        ts_lay.setContentsMargins(14, 8, 12, 8)
        ts_lay.setSpacing(10)

        lbl_ws_title = QLabel("Không Gian Sản Xuất")
        lbl_ws_title.setObjectName("PageHeading")
        lbl_ws_title.setWordWrap(False)
        ts_lay.addWidget(lbl_ws_title)

        self.lbl_active_cfg = QLabel("")
        self.lbl_active_cfg.setObjectName("SubtleHint")
        self.lbl_active_cfg.setWordWrap(True)
        self.lbl_active_cfg.setStyleSheet("color: #CBD5E1; font-size: 12px; font-weight: 600; padding-left: 6px;")
        ts_lay.addWidget(self.lbl_active_cfg, 1)

        btn_jump_cfg = QPushButton("Chỉnh cấu hình ↗")
        btn_jump_cfg.setObjectName("GhostLinkBtn")
        btn_jump_cfg.setToolTip("Mở trang Cấu Hình Video (Thị trường, Giọng đọc, Hook, Tốc độ, Khung hình)")
        btn_jump_cfg.clicked.connect(self._jump_to_video_config)
        ts_lay.addWidget(btn_jump_cfg)
        root_lay.addWidget(top_strip)

        # Main 2-Column Resizable QSplitter (41% Left Input : 59% Right Unified Render Queue + Log)
        self.main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_splitter.setChildrenCollapsible(False)

        # === LEFT COLUMN: CREATE TASK & INPUT SOURCE ===
        link_card, l = _make_card()

        # Recessed Segmented Mode Switcher
        mode_track, mode_row = _make_segment_track()
        self.work_mode_grp = QButtonGroup(self)
        self.work_mode_grp.setExclusive(True)
        self.btn_mode_review = QPushButton("🎙️ Review AI")
        self.btn_mode_review.setObjectName("PillBtn")
        self.btn_mode_review.setCheckable(True)
        self.btn_mode_condense = QPushButton("✂️ Thu Gọn Gốc")
        self.btn_mode_condense.setObjectName("PillBtn")
        self.btn_mode_condense.setCheckable(True)
        self.btn_mode_condense.setToolTip(
            "Giữ nguyên âm thanh & lời thoại thật của video gốc (không chèn giọng AI).\n"
            "AI tự gọt bỏ đoạn rườm rà và giữ lại các mảng liền mạch đủ Mở – Thân – Kết."
        )
        self.btn_mode_doc = QPushButton("🎬 Phóng Sự 50/50")
        self.btn_mode_doc.setObjectName("PillBtn")
        self.btn_mode_doc.setCheckable(True)
        self.btn_mode_doc.setToolTip(
            "Chế độ Phóng Sự Mini-Doc (50% Giọng Dẫn + B-Roll cắt nhanh 2–4s ↔ 50% Tiếng Gốc nhân vật 4–12s).\n"
            "Phá sạch dấu vân tay cả âm thanh lẫn hình ảnh (Fair Use), vẫn giữ cảm xúc thật!"
        )
        saved_wmode = str(self.cfg.get("default_work_mode") or "review").strip().lower()
        self._active_work_mode = saved_wmode if saved_wmode in ("review", "condense", "documentary") else "review"
        if self._active_work_mode == "condense":
            self.btn_mode_condense.setChecked(True)
        elif self._active_work_mode == "documentary":
            self.btn_mode_doc.setChecked(True)
        else:
            self.btn_mode_review.setChecked(True)
        self.work_mode_grp.addButton(self.btn_mode_review, 0)
        self.work_mode_grp.addButton(self.btn_mode_condense, 1)
        self.work_mode_grp.addButton(self.btn_mode_doc, 2)
        self.work_mode_grp.idClicked.connect(self._on_work_mode_clicked)
        mode_row.addWidget(self.btn_mode_review, 1)
        mode_row.addWidget(self.btn_mode_condense, 1)
        mode_row.addWidget(self.btn_mode_doc, 1)
        l.addWidget(mode_track)

        link_hdr = QHBoxLayout()
        self.lbl_src_hdr = _lbl("Nguồn Video (YouTube / TikTok / Local)", "SectionTitle")
        self.lbl_src_hdr.setWordWrap(False)
        link_hdr.addWidget(self.lbl_src_hdr)
        self.lbl_link_counter = QLabel("Chưa dán link")
        self.lbl_link_counter.setObjectName("CountBadge")
        link_hdr.addWidget(self.lbl_link_counter)
        link_hdr.addStretch()
        btn_local = QPushButton("+ File từ máy")
        btn_local.setObjectName("QuickPct")
        btn_local.clicked.connect(self._pick_local_files)
        link_hdr.addWidget(btn_local)
        l.addLayout(link_hdr)

        self.src_input = QPlainTextEdit()
        self.src_input.setPlaceholderText(
            "• Dán 1 link YouTube/TikTok → làm 1 video riêng\n"
            "• Dán từ 2 link trở lên (mỗi dòng 1 link) → tự động gộp tinh hoa thành 1 video tổng hợp!"
        )
        self.src_input.setFixedHeight(124)
        saved_links = str(self.cfg.get("last_input_links") or "")
        if saved_links:
            self.src_input.setPlainText(saved_links)
        self._links_save_timer = QTimer(self)
        self._links_save_timer.setSingleShot(True)
        self._links_save_timer.setInterval(400)
        self._links_save_timer.timeout.connect(self._persist_input_links)
        self.src_input.textChanged.connect(self._on_src_input_changed)
        l.addWidget(self.src_input)

        # Quick per-run controls with live synchronized preset chip highlights
        q_pct_row = QHBoxLayout()
        q_pct_row.setSpacing(6)
        lbl_q_pct = _lbl("Thời lượng:")
        lbl_q_pct.setWordWrap(False)
        lbl_q_pct.setFixedWidth(106)
        q_pct_row.addWidget(lbl_q_pct)
        self.spn_pct = QSpinBox()
        self.spn_pct.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.spn_pct.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.spn_pct.setRange(5, 90)
        self.spn_pct.setValue(int(self.cfg.get("default_duration_percent", 25)))
        self.spn_pct.setSuffix("%")
        self.spn_pct.setMinimumWidth(88)
        self.spn_pct.valueChanged.connect(self._on_quick_run_param_changed)
        q_pct_row.addWidget(self.spn_pct)
        self._pct_preset_btns: list[QPushButton] = []
        for pval in (15, 25, 40, 50):
            pb = QPushButton(f"{pval}%")
            pb.setObjectName("QuickPct")
            pb._pct_val = pval
            pb.clicked.connect(lambda _=False, btn=pb: self.spn_pct.setValue(int(getattr(btn, "_pct_val", 25))))
            q_pct_row.addWidget(pb)
            self._pct_preset_btns.append(pb)
        q_pct_row.addStretch()
        l.addLayout(q_pct_row)

        q_ch_row = QHBoxLayout()
        q_ch_row.setSpacing(6)
        lbl_q_ch = _lbl("Gom cùng kênh:")
        lbl_q_ch.setWordWrap(False)
        lbl_q_ch.setFixedWidth(106)
        q_ch_row.addWidget(lbl_q_ch)
        self.spn_auto_extra = QSpinBox()
        self.spn_auto_extra.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.spn_auto_extra.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.spn_auto_extra.setRange(0, 15)
        self.spn_auto_extra.setValue(int(self.cfg.get("default_auto_channel_extra_count", 0)))
        self.spn_auto_extra.setSpecialValueText("0 (Tắt)")
        self.spn_auto_extra.setPrefix("+")
        self.spn_auto_extra.setSuffix(" vid")
        self.spn_auto_extra.setMinimumWidth(88)
        self.spn_auto_extra.setToolTip(
            "0 = Chỉ chạy đúng link dán ở trên.\n"
            "Điền > 0 = Giữ Link #1 làm Hook chính, tự vào đúng kênh đó tìm ngẫu nhiên thêm N video khác rồi gộp chung!"
        )
        self.spn_auto_extra.valueChanged.connect(self._on_quick_run_param_changed)
        q_ch_row.addWidget(self.spn_auto_extra)
        self._extra_preset_btns: list[tuple[int, QPushButton]] = []
        for nval, nlbl in ((0, "Tắt"), (5, "+5"), (7, "+7"), (10, "+10")):
            nb = QPushButton(nlbl)
            nb.setObjectName("QuickPct")
            nb.clicked.connect(lambda _=False, v=nval: self.spn_auto_extra.setValue(v))
            q_ch_row.addWidget(nb)
            self._extra_preset_btns.append((nval, nb))
        q_ch_row.addStretch()
        l.addLayout(q_ch_row)

        q_part_row = QHBoxLayout()
        q_part_row.setSpacing(6)
        lbl_q_part = _lbl("Chia Part:")
        lbl_q_part.setWordWrap(False)
        lbl_q_part.setFixedWidth(106)
        q_part_row.addWidget(lbl_q_part)
        self.spn_parts = QSpinBox()
        self.spn_parts.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.spn_parts.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.spn_parts.setRange(0, 10)
        self.spn_parts.setValue(int(self.cfg.get("default_split_parts", 0)))
        self.spn_parts.setSpecialValueText("0 (Tắt)")
        self.spn_parts.setSuffix(" part")
        self.spn_parts.setMinimumWidth(88)
        self.spn_parts.setToolTip(
            "0 = Xuất liền 1 video như bình thường.\n"
            "Nhập >= 2 = AI tự chọn điểm cắt kịch tính & tạo track chữ Part 1, Part 2... ở CapCut PC\n"
            "(kèm gợi ý câu hỏi mở đầu hấp dẫn cho từng Part sau để bạn kéo cắt nhanh chuẩn xác)."
        )
        self.spn_parts.valueChanged.connect(self._on_quick_run_param_changed)
        q_part_row.addWidget(self.spn_parts)
        self._part_preset_btns: list[tuple[int, QPushButton]] = []
        for pval, plbl in ((0, "Tắt"), (2, "2"), (3, "3"), (4, "4"), (5, "5")):
            ptb = QPushButton(plbl)
            ptb.setObjectName("QuickPct")
            ptb.clicked.connect(lambda _=False, v=pval: self.spn_parts.setValue(v))
            q_part_row.addWidget(ptb)
            self._part_preset_btns.append((pval, ptb))
        q_part_row.addStretch()
        l.addLayout(q_part_row)

        # Subtitle Mode row (shown ONLY in Smart Condense mode)
        self.condense_sub_widget = QWidget()
        self.condense_sub_widget.setObjectName("TransparentBox")
        cs_row = QHBoxLayout(self.condense_sub_widget)
        cs_row.setContentsMargins(0, 0, 0, 0)
        cs_row.setSpacing(6)
        lbl_cs = _lbl("Phụ đề:")
        lbl_cs.setWordWrap(False)
        lbl_cs.setFixedWidth(106)
        cs_row.addWidget(lbl_cs)
        self.cmb_condense_sub = QComboBox()
        self.cmb_condense_sub.addItem("Giữ phụ đề ngôn ngữ gốc", "original")
        self.cmb_condense_sub.addItem("Dịch phụ đề sang ngôn ngữ đích", "translate")
        self.cmb_condense_sub.addItem("Tắt phụ đề", "off")
        saved_csub = str(((self.cfg.get("mode_profiles") or {}).get("condense") or {}).get("subtitle_mode") or "original")
        idx_cs = self.cmb_condense_sub.findData(saved_csub)
        self.cmb_condense_sub.setCurrentIndex(idx_cs if idx_cs >= 0 else 0)
        self.cmb_condense_sub.currentIndexChanged.connect(self._on_quick_run_param_changed)
        cs_row.addWidget(self.cmb_condense_sub, 1)
        l.addWidget(self.condense_sub_widget)

        l.addStretch(1)

        act_row = QHBoxLayout()
        act_row.setSpacing(8)
        self.btn_run_now = QPushButton("▶  Bắt Đầu Chạy")
        self.btn_run_now.setObjectName("PrimaryBtn")
        self.btn_run_now.setToolTip(
            "Đưa vào Danh sách & bắt đầu render ngay (nếu máy đang chạy bài khác sẽ tự động xếp chạy nối tiếp luôn!)"
        )
        self.btn_run_now.clicked.connect(self._run_immediate)
        self.btn_add_q = QPushButton("+ Hàng Đợi")
        self.btn_add_q.setToolTip(
            "Thêm vào Danh sách Render (nếu đang chạy dở máy sẽ tự động render tiếp bài này mà không cần bấm lại!)"
        )
        self.btn_add_q.clicked.connect(self._add_to_queue)
        self.btn_stop = QPushButton("■ Dừng")
        self.btn_stop.setObjectName("DangerBtn")
        self.btn_stop.setFixedWidth(82)
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_worker)
        act_row.addWidget(self.btn_run_now, 2)
        act_row.addWidget(self.btn_add_q, 1)
        act_row.addWidget(self.btn_stop)
        l.addLayout(act_row)

        # === RIGHT SPLITTER: UNIFIED RENDER QUEUE + INLINE COPY (TOP) & STEPPER/LOG (BOTTOM) ===
        self.right_splitter = QSplitter(Qt.Orientation.Vertical)
        self.right_splitter.setChildrenCollapsible(False)

        q_card, ql = _make_card()
        qh = QHBoxLayout()
        qh.setSpacing(6)
        self.chk_q_all = QCheckBox("Tất cả")
        self.chk_q_all.setToolTip("Tích chọn toàn bộ danh sách để xóa sạch 1 phát")
        self.chk_q_all.toggled.connect(self._on_select_all_queue_toggled)
        qh.addWidget(self.chk_q_all)
        self.lbl_q_hdr = _lbl("Danh Sách Render", "SectionTitle")
        self.lbl_q_hdr.setWordWrap(False)
        qh.addWidget(self.lbl_q_hdr)
        self.lbl_queue_count = QLabel("0 mục")
        self.lbl_queue_count.setObjectName("CountBadge")
        qh.addWidget(self.lbl_queue_count)
        qh.addStretch()
        self.btn_run_q = QPushButton("▶ Chạy chờ")
        self.btn_run_q.setObjectName("CopyAccentBtn")
        self.btn_run_q.setToolTip("Chạy toàn bộ các mục đang ở trạng thái Chờ")
        self.btn_run_q.clicked.connect(self._run_queue)
        self.btn_retry_q = QPushButton("↻ Chạy lại")
        self.btn_retry_q.setToolTip("Chạy lại các mục đã tích chọn (hoặc toàn bộ mục bị lỗi)")
        self.btn_retry_q.clicked.connect(self._retry_queue_jobs)
        self.btn_del_q = QPushButton("🗑 Xóa")
        self.btn_del_q.setObjectName("DangerBtn")
        self.btn_del_q.setToolTip("Xóa ngay tất cả các mục đã tích chọn khỏi danh sách (tích 'Tất cả' để xóa hết 1 phát)")
        self.btn_del_q.clicked.connect(self._remove_selected_queue)
        qh.addWidget(self.btn_run_q)
        qh.addWidget(self.btn_retry_q)
        qh.addWidget(self.btn_del_q)
        ql.addLayout(qh)

        # Keep hidden q_table synced for programmatic compatibility while rendering rich unified QueueRowCards
        self.q_table = QTableWidget(0, 3)
        self.q_table.setVisible(False)

        self.queue_stack = QStackedWidget()
        q_empty = QFrame()
        q_empty.setObjectName("EmptyStateBox")
        qe_lay = QVBoxLayout(q_empty)
        qe_lay.setContentsMargins(18, 22, 18, 22)
        qe_lbl = QLabel(
            "Danh sách render đang trống\n"
            "• Dán link bên trái rồi bấm '▶ Bắt Đầu Chạy' hoặc '+ Hàng Đợi' (đang chạy mà thêm mới máy sẽ tự render nối tiếp luôn).\n"
            "• Bài nào render xong sẽ hiện sẵn nút nhỏ 'Copy Title' và 'Title+#Tag' ngay cạnh để sao chép."
        )
        qe_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        qe_lbl.setWordWrap(True)
        qe_lbl.setStyleSheet("color: #9AA8BC; font-size: 12px; line-height: 1.45;")
        qe_lay.addStretch()
        qe_lay.addWidget(qe_lbl)
        qe_lay.addStretch()

        self.q_scroll = QScrollArea()
        self.q_scroll.setWidgetResizable(True)
        self.q_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.q_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        self.q_cards_host = QWidget()
        self.q_cards_host.setObjectName("TransparentBox")
        self.q_cards_lay = QVBoxLayout(self.q_cards_host)
        self.q_cards_lay.setContentsMargins(0, 2, 4, 2)
        self.q_cards_lay.setSpacing(6)
        self.q_cards_lay.addStretch()
        self.q_scroll.setWidget(self.q_cards_host)

        self.queue_stack.addWidget(q_empty)
        self.queue_stack.addWidget(self.q_scroll)
        ql.addWidget(self.queue_stack, 1)
        self.right_splitter.addWidget(q_card)

        # Progress Stepper & Collapsible Log Card
        log_card, ll = _make_card()
        lh = QHBoxLayout()
        lh.setSpacing(6)
        lh.addWidget(_lbl("Tiến Độ & Nhật Ký", "SectionTitle"))
        lh.addStretch()
        self.btn_toggle_log = QPushButton("Thu gọn Log")
        self.btn_toggle_log.setObjectName("QuickPct")
        self.btn_toggle_log.clicked.connect(lambda: self._toggle_log_panel())
        btn_copy_log = QPushButton("Sao chép Log")
        btn_copy_log.setObjectName("QuickPct")
        btn_copy_log.clicked.connect(lambda: QApplication.clipboard().setText(self.log_view.toPlainText()))
        btn_clr_log = QPushButton("Xóa Log")
        btn_clr_log.setObjectName("QuickPct")
        btn_clr_log.clicked.connect(lambda: self.log_view.clear())
        lh.addWidget(self.btn_toggle_log)
        lh.addWidget(btn_copy_log)
        lh.addWidget(btn_clr_log)
        ll.addLayout(lh)

        # 5-Stage Pipeline Stepper
        step_row = QHBoxLayout()
        step_row.setSpacing(6)
        self._step_pills: list[QLabel] = []
        for s_lbl in ("1. Tải nguồn", "2. Tách cảnh", "3. Kịch bản AI", "4. Giọng & Sub", "5. Xuất CapCut"):
            sp = QLabel(s_lbl)
            sp.setObjectName("StepPill")
            sp.setAlignment(Qt.AlignmentFlag.AlignCenter)
            sp.setProperty("stepState", "idle")
            step_row.addWidget(sp, 1)
            self._step_pills.append(sp)
        ll.addLayout(step_row)

        self.lbl_status = _lbl("Sẵn sàng — dán link bên trái rồi bấm '▶ Bắt Đầu Chạy' (Ctrl+Enter).", "SubtleHint")
        self.prog_bar = QProgressBar()
        self.prog_bar.setFixedHeight(7)
        self.prog_bar.setTextVisible(False)
        self.prog_bar.setValue(0)
        ll.addWidget(self.lbl_status)
        ll.addWidget(self.prog_bar)

        self.log_view = QTextEdit()
        self.log_view.setObjectName("LogView")
        self.log_view.setReadOnly(True)
        self.log_view.document().setDocumentMargin(8)
        self.log_view.setPlaceholderText("Nhật ký xử lý chi tiết sẽ hiển thị tại đây ngay khi bắt đầu chạy video...")
        ll.addWidget(self.log_view, 1)
        self.right_splitter.addWidget(log_card)
        self.right_splitter.setStretchFactor(0, 64)
        self.right_splitter.setStretchFactor(1, 36)

        self.main_splitter.addWidget(link_card)
        self.main_splitter.addWidget(self.right_splitter)
        self.main_splitter.setStretchFactor(0, 41)
        self.main_splitter.setStretchFactor(1, 59)
        self.main_splitter.splitterMoved.connect(lambda *_: self._sync_responsive_compact_labels())
        root_lay.addWidget(self.main_splitter, 1)

        self._update_link_counter_badge()
        return page

    # ------------------------------------------------------------------ PAGE 2: VIDEO CONFIG (2-COLUMN BENTO + STICKY SAVE)
    def _build_video_config_page(self) -> QWidget:
        wrapper = QWidget()
        w_lay = QVBoxLayout(wrapper)
        w_lay.setContentsMargins(0, 0, 0, 0)
        w_lay.setSpacing(0)

        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(20, 16, 20, 16)
        lay.setSpacing(12)

        hdr_row = QHBoxLayout()
        hdr_row.addWidget(_lbl("Cấu Hình Sản Xuất Video", "PageHeading"))
        hdr_row.addStretch()
        lbl_p2_sub = _lbl("Thiết lập giọng đọc, hook âm thanh gốc, tốc độ, khung hình và đích xuất mặc định.", "SubtleHint")
        lbl_p2_sub.setWordWrap(False)
        hdr_row.addWidget(lbl_p2_sub)
        lay.addLayout(hdr_row)

        # Bento Row 1 (2 Columns): Market/Language (Left) | CapCut Voice (Right)
        r1 = QHBoxLayout()
        r1.setSpacing(12)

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
        l1.addWidget(
            _lbl(
                "Thời lượng (%) và Gom video cùng kênh nằm sẵn ngoài trang Không Gian Chạy để chỉnh nhanh từng lượt.",
                "SubtleHint",
            )
        )
        l1.addStretch()

        c2, l2 = _make_card()
        self.voice_card = c2
        l2.addWidget(_lbl("Giọng Đọc (CapCut / Tự Train)", "SectionTitle"))
        self.lbl_voice_condense_note = _lbl(
            "● Đang ở chế độ Thu Gọn Gốc — giữ nguyên tiếng thật của video gốc, không chèn giọng AI.",
            "SubtleHint",
        )
        self.lbl_voice_condense_note.setStyleSheet("color: #34D399; font-size: 12px;")
        self.lbl_voice_condense_note.setVisible(False)
        l2.addWidget(self.lbl_voice_condense_note)

        vp_track, vp_row = _make_segment_track()
        self.vprov_grp = QButtonGroup(self)
        self.vprov_grp.setExclusive(True)
        saved_vp = str(self.cfg.get("default_voice_provider") or "capcut").strip().lower()
        for vp_idx, (vp_lbl, vp_val) in enumerate([
            ("🎙️ Giọng CapCut", "capcut"),
            ("🧬 Tự Train (GPT-SoVITS)", "gptsovits"),
        ]):
            vb = QPushButton(vp_lbl)
            vb.setObjectName("PillBtn")
            vb.setCheckable(True)
            if saved_vp == vp_val:
                vb.setChecked(True)
            self.vprov_grp.addButton(vb, vp_idx)
            vp_row.addWidget(vb, 1)
        if self.vprov_grp.checkedId() < 0:
            self.vprov_grp.button(0).setChecked(True)
        self.vprov_grp.idClicked.connect(lambda _id: self._on_voice_provider_changed())
        l2.addWidget(vp_track)

        self.chk_ai_voice = QCheckBox()
        self.chk_ai_voice.setChecked(bool(self.cfg.get("default_auto_voice", True)))
        self.chk_ai_voice.toggled.connect(self._toggle_manual_voice)
        self.w_ai_voice_row = _make_wrapped_checkbox(self.chk_ai_voice, "AI tự chọn giọng CapCut hợp chủ đề & xu hướng (lọc theo quốc gia)")
        l2.addWidget(self.w_ai_voice_row)

        v_row = QHBoxLayout()
        v_row.setSpacing(8)
        self.cmb_voice = QComboBox()
        self.cmb_voice.setEnabled(not self.chk_ai_voice.isChecked())
        self.cmb_voice.currentIndexChanged.connect(self._refresh_active_cfg_summary)
        self.btn_preview = QPushButton("▶ Nghe thử")
        self.btn_preview.setEnabled(not self.chk_ai_voice.isChecked())
        self.btn_preview.setFixedWidth(98)
        self.btn_preview.clicked.connect(self._preview_voice)
        self.btn_manage_gsv = QPushButton("🧬 Train / Kho")
        self.btn_manage_gsv.setFixedWidth(112)
        self.btn_manage_gsv.setToolTip("Train giọng mới 1-Click, thêm giọng từ Drive/.zip & bật Server GPT-SoVITS")
        self.btn_manage_gsv.clicked.connect(self._open_gptsovits_manager)
        self.btn_manage_gsv.setVisible(saved_vp == "gptsovits")
        v_row.addWidget(self.cmb_voice, 1)
        v_row.addWidget(self.btn_preview)
        v_row.addWidget(self.btn_manage_gsv)
        l2.addLayout(v_row)
        l2.addStretch()

        r1.addWidget(c1, 1)
        r1.addWidget(c2, 1)
        lay.addLayout(r1)

        # Bento Row 2 (2 Columns): Original Audio Hook (Left) | Output Destination (Right)
        r2 = QHBoxLayout()
        r2.setSpacing(12)

        c3_hook, l3h = _make_card()
        l3h.addWidget(_lbl("Hook Âm Thanh Gốc", "SectionTitle"))
        l3h.addWidget(_lbl("Tự tìm khoảnh khắc cao trào nhất và cắt tròn câu nói hoàn chỉnh:", "SubtleHint"))
        hook_track, hook_row = _make_segment_track()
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
        l3h.addWidget(hook_track)
        self.lbl_hook_condense_note = _lbl(
            "● Chế độ Thu Gọn Gốc tự tắt lặp Hook để tránh phát lại cùng 1 câu nói gốc 2 lần.",
            "SubtleHint",
        )
        self.lbl_hook_condense_note.setStyleSheet("color: #34D399; font-size: 11.5px;")
        self.lbl_hook_condense_note.setVisible(False)
        l3h.addWidget(self.lbl_hook_condense_note)
        l3h.addStretch()

        c3_out, l3o = _make_card()
        l3o.addWidget(_lbl("Đích Xuất Thành Phẩm", "SectionTitle"))
        out_track, out_row = _make_segment_track()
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
        l3o.addWidget(out_track)
        self.chk_skip_mp4 = QCheckBox()
        self.chk_skip_mp4.setChecked(bool(self.cfg.get("default_skip_master_mp4", False)))
        self.chk_skip_mp4.setEnabled(self.out_grp.checkedId() == 1)
        self.chk_skip_mp4.stateChanged.connect(lambda _s: self._refresh_active_cfg_summary())
        self.out_grp.idClicked.connect(lambda i: self.chk_skip_mp4.setEnabled(i == 1))
        l3o.addWidget(
            _make_wrapped_checkbox(
                self.chk_skip_mp4,
                "Chỉ xuất dự án CapCut PC (bỏ qua ghép file MP4 xem trước)",
                "Tăng tốc độ hoàn tất và tiết kiệm dung lượng ổ cứng khi chỉ dựng tiếp trong CapCut.",
            )
        )
        l3o.addStretch()

        r2.addWidget(c3_hook, 1)
        r2.addWidget(c3_out, 1)
        lay.addLayout(r2)

        # Bento Row 3 (Full Width, 2 Internal Columns): Speed/Volume (Left) | Frame/Mirror/Quality (Right)
        c4, l4 = _make_card()
        l4.addWidget(_lbl("Hậu Kỳ Tốc Độ, Âm Lượng, Khung Hình & Xử Lý Hình Ảnh", "SectionTitle"))
        post_cols = QHBoxLayout()
        post_cols.setSpacing(20)

        left_post = QVBoxLayout()
        left_post.setSpacing(10)
        left_post.addWidget(_lbl("Tốc độ video đầu ra (giữ khớp 100% hình, tiếng & phụ đề):"))
        spd_r = QHBoxLayout()
        spd_r.setSpacing(5)
        self.spn_speed = QDoubleSpinBox()
        self.spn_speed.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.spn_speed.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.spn_speed.setRange(0.75, 2.00)
        self.spn_speed.setSingleStep(0.05)
        self.spn_speed.setDecimals(2)
        self.spn_speed.setSuffix("x")
        self.spn_speed.setValue(float(self.cfg.get("default_final_speed", 1.0)))
        self.spn_speed.setMinimumWidth(88)
        self.spn_speed.valueChanged.connect(self._refresh_active_cfg_summary)
        spd_r.addWidget(self.spn_speed)
        self._spd_preset_btns: list[tuple[float, QPushButton]] = []
        for sval in (1.0, 1.15, 1.20, 1.30, 1.40):
            lbl_s = "1.0x" if sval == 1.0 else f"{sval:.2f}x"
            sb = QPushButton(lbl_s)
            sb.setObjectName("QuickPct")
            sb.clicked.connect(lambda _=False, v=sval: self.spn_speed.setValue(v))
            spd_r.addWidget(sb)
            self._spd_preset_btns.append((sval, sb))
        spd_r.addStretch()
        left_post.addLayout(spd_r)

        left_post.addWidget(_lbl("Âm lượng tổng đầu ra (có cân bằng chống vỡ tiếng):"))
        vol_r = QHBoxLayout()
        vol_r.setSpacing(5)
        self.spn_vol = QSpinBox()
        self.spn_vol.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.spn_vol.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.spn_vol.setRange(20, 1000)
        self.spn_vol.setSingleStep(10)
        self.spn_vol.setSuffix("%")
        self.spn_vol.setValue(int(self.cfg.get("default_final_volume_pct", 100)))
        self.spn_vol.setMinimumWidth(88)
        self.spn_vol.setToolTip("100% = 0 dB • 200% = +6 dB • 400% = +12 dB • 1000% = +20 dB")
        self.spn_vol.valueChanged.connect(self._refresh_active_cfg_summary)
        vol_r.addWidget(self.spn_vol)
        self._vol_preset_btns: list[tuple[int, QPushButton]] = []
        for vlabel, vval in (("100%", 100), ("+6dB", 200), ("+12dB", 400), ("Max 20dB", 1000)):
            vb = QPushButton(vlabel)
            vb.setObjectName("QuickPct")
            vb.clicked.connect(lambda _=False, v=vval: self.spn_vol.setValue(v))
            vol_r.addWidget(vb)
            self._vol_preset_btns.append((vval, vb))
        vol_r.addStretch()
        left_post.addLayout(vol_r)

        self.chk_keep_orig_audio = QCheckBox()
        self.chk_keep_orig_audio.setChecked(bool(self.cfg.get("default_keep_original_audio", False)))
        left_post.addWidget(
            _make_wrapped_checkbox(
                self.chk_keep_orig_audio,
                "Giữ âm thanh gốc video (nền nhỏ dưới giọng AI)",
                "Bật để giữ tiếng gốc của video nguồn (thường chỉnh 10%–20% để nghe tiếng động thật mà không đè giọng đọc).",
            )
        )
        self.orig_audio_row_widget = QWidget()
        orig_vol_r = QHBoxLayout(self.orig_audio_row_widget)
        orig_vol_r.setContentsMargins(24, 0, 0, 0)
        orig_vol_r.setSpacing(5)
        self.spn_orig_vol = QSpinBox()
        self.spn_orig_vol.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.spn_orig_vol.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.spn_orig_vol.setRange(0, 100)
        self.spn_orig_vol.setSingleStep(5)
        self.spn_orig_vol.setSuffix("%")
        self.spn_orig_vol.setValue(int(self.cfg.get("default_original_audio_volume_pct", 15)))
        self.spn_orig_vol.setMinimumWidth(78)
        self.spn_orig_vol.setToolTip("Âm lượng tiếng gốc (100% = gốc nguyên bản, khuyên dùng 10%–20% làm nền)")
        self.spn_orig_vol.valueChanged.connect(self._refresh_active_cfg_summary)
        orig_vol_r.addWidget(self.spn_orig_vol)
        for ov_lbl, ov_val in (("10%", 10), ("15%", 15), ("20%", 20), ("30%", 30), ("100%", 100)):
            ovb = QPushButton(ov_lbl)
            ovb.setObjectName("QuickPct")
            ovb.clicked.connect(lambda _=False, v=ov_val: self.spn_orig_vol.setValue(v))
            orig_vol_r.addWidget(ovb)
        orig_vol_r.addStretch()
        self.orig_audio_row_widget.setVisible(self.chk_keep_orig_audio.isChecked())
        self.chk_keep_orig_audio.toggled.connect(lambda checked: (self.orig_audio_row_widget.setVisible(bool(checked)), self._refresh_active_cfg_summary()))
        left_post.addWidget(self.orig_audio_row_widget)
        left_post.addStretch()

        right_post = QVBoxLayout()
        right_post.setSpacing(8)
        fr_top = QHBoxLayout()
        fr_top.setSpacing(8)
        self.chk_pause_frame = QCheckBox()
        self.chk_pause_frame.setChecked(bool(self.cfg.get("default_pause_for_frame_edit", False)))
        self.chk_pause_frame.toggled.connect(self._refresh_active_cfg_summary)
        fr_top.addWidget(
            _make_wrapped_checkbox(
                self.chk_pause_frame,
                "Tạm dừng mở bảng Chỉnh Khung Hình trên video vừa tải",
            ),
            1,
        )
        btn_edit_frame = QPushButton("Chỉnh Khung Hình...")
        btn_edit_frame.clicked.connect(self._open_frame_studio)
        fr_top.addWidget(btn_edit_frame)
        right_post.addLayout(fr_top)

        self.lbl_frame_summary = _lbl(f"Khung hình: {format_frame_summary(self.frame_transform)}", "SubtleHint")
        self.lbl_frame_summary.setStyleSheet(
            "background:#0E121A; border:1px solid #1F2838; border-radius:6px; padding:5px 10px; color:#93C5FD; font-size:12px;"
        )
        right_post.addWidget(self.lbl_frame_summary)

        self.chk_random_mirror = QCheckBox()
        self.chk_random_mirror.setChecked(bool(self.cfg.get("default_random_mirror", False)))
        self.chk_random_mirror.toggled.connect(self._refresh_active_cfg_summary)
        right_post.addWidget(
            _make_wrapped_checkbox(
                self.chk_random_mirror,
                "Lật gương ngẫu nhiên khoảng 30% số cảnh",
                "OpenCV tự động bỏ qua các đoạn phát hiện có chữ/phụ đề để hạn chế chữ bị đảo ngược.",
            )
        )

        self.chk_max_quality_ai = QCheckBox()
        self.chk_max_quality_ai.setChecked(bool(self.cfg.get("max_quality_ai", False)))
        self.chk_max_quality_ai.toggled.connect(self._refresh_active_cfg_summary)
        right_post.addWidget(
            _make_wrapped_checkbox(
                self.chk_max_quality_ai,
                "Chất lượng AI Tối Đa (Max Quality)",
                "Đọc lưới ảnh 4×4 Full HD sắc nét và bật thêm bước kiểm duyệt chuốt lời Pass 3B.",
            )
        )
        right_post.addStretch()

        post_cols.addLayout(left_post, 48)
        post_cols.addLayout(right_post, 52)
        l4.addLayout(post_cols)
        lay.addWidget(c4)
        lay.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        scroll.setWidget(page)
        w_lay.addWidget(scroll, 1)

        # Sticky Footer outside QScrollArea (always visible on 1366x768 & 150% DPI!)
        footer = QFrame()
        footer.setObjectName("StickyFooter")
        f_lay = QHBoxLayout(footer)
        f_lay.setContentsMargins(20, 10, 20, 10)
        lbl_f2 = _lbl("Các thay đổi trên trang này được áp dụng cho mọi tác vụ mới.", "SubtleHint")
        lbl_f2.setWordWrap(False)
        f_lay.addWidget(lbl_f2)
        f_lay.addStretch()
        btn_save_vcfg = QPushButton("Lưu Cấu Hình Mặc Định")
        btn_save_vcfg.setObjectName("PrimaryBtn")
        btn_save_vcfg.clicked.connect(self._save_video_config)
        f_lay.addWidget(btn_save_vcfg)
        w_lay.addWidget(footer)
        return wrapper

    # ------------------------------------------------------------------ PAGE 3: SYSTEM SETTINGS (BENTO + SCROLL + STICKY SAVE)
    def _build_settings_page(self) -> QWidget:
        wrapper = QWidget()
        w_lay = QVBoxLayout(wrapper)
        w_lay.setContentsMargins(0, 0, 0, 0)
        w_lay.setSpacing(0)

        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(20, 16, 20, 16)
        lay.setSpacing(12)

        hdr_row = QHBoxLayout()
        hdr_row.addWidget(_lbl("Cài Đặt Hệ Thống & Kết Nối", "PageHeading"))
        hdr_row.addStretch()
        lbl_p3_sub = _lbl("Quản lý Bộ não AI, Cookie YouTube Cloud, Thư mục CapCut PC và Bộ nhớ đệm.", "SubtleHint")
        lbl_p3_sub.setWordWrap(False)
        hdr_row.addWidget(lbl_p3_sub)
        lay.addLayout(hdr_row)

        # Bento Row 1 (Full Width): AI Brain Selector
        c1, l1 = _make_card()
        l1.addWidget(_lbl("Bộ Não AI Đạo Diễn", "SectionTitle"))

        ai_track, ai_row = _make_segment_track()
        self.ai_grp = QButtonGroup(self)
        self.ai_grp.setExclusive(True)
        b_agy = QPushButton("⚡ Gemini CLI (Antigravity — AGY)")
        b_agy.setObjectName("PillBtn")
        b_agy.setCheckable(True)
        b_codex = QPushButton("🧠 API / Model")
        b_codex.setObjectName("PillBtn")
        b_codex.setCheckable(True)
        b_custom = QPushButton("🔌 API Tùy Chỉnh (URL + Key + Model)")
        b_custom.setObjectName("PillBtn")
        b_custom.setCheckable(True)
        cur_backend = str(self.cfg.get("ai_backend") or "agy").strip().lower()
        if cur_backend == "codex":
            b_codex.setChecked(True)
        elif cur_backend.startswith("custom:"):
            b_custom.setChecked(True)
        else:
            b_agy.setChecked(True)
        self.ai_grp.addButton(b_agy, 0)
        self.ai_grp.addButton(b_codex, 1)
        self.ai_grp.addButton(b_custom, 2)
        ai_row.addWidget(b_agy, 1)
        ai_row.addWidget(b_codex, 1)
        ai_row.addWidget(b_custom, 1)
        l1.addWidget(ai_track)

        # Panel A: Antigravity CLI
        self.agy_panel = QWidget()
        self.agy_panel.setObjectName("TransparentBox")
        agy_v = QVBoxLayout(self.agy_panel)
        agy_v.setContentsMargins(0, 4, 0, 0)
        agy_v.setSpacing(8)
        exe_path = AntigravityProcessor.executable() or "Chưa cài (bấm Đăng nhập Google sẽ tự tải & cài đặt)"
        self.lbl_agy_status = _lbl(f"CLI: {exe_path}", "SubtleHint")
        agy_v.addWidget(self.lbl_agy_status)

        agy_mdl_row = QHBoxLayout()
        agy_mdl_row.setSpacing(8)
        lbl_agy_m = _lbl("Model AGY:")
        lbl_agy_m.setWordWrap(False)
        agy_mdl_row.addWidget(lbl_agy_m)
        self.cmb_agy_model = QComboBox()
        self.cmb_agy_model.setMinimumWidth(280)
        self._populate_agy_model_combo(force_refresh=False)
        self.cmb_agy_model.currentIndexChanged.connect(self._on_agy_model_changed)
        agy_mdl_row.addWidget(self.cmb_agy_model, 1)
        btn_agy_reload_m = QPushButton("↻ Tải lại Model")
        btn_agy_reload_m.setToolTip("Quét trực tiếp danh sách model mới nhất từ lệnh `agy models`")
        btn_agy_reload_m.clicked.connect(lambda: self._populate_agy_model_combo(force_refresh=True))
        agy_mdl_row.addWidget(btn_agy_reload_m)
        agy_v.addLayout(agy_mdl_row)

        self.lbl_agy_quota = _lbl("⚡ Quota Gemini còn lại: đang kiểm tra...", "SubtleHint")
        self.lbl_agy_quota.setStyleSheet(
            "background:#0E121A; border:1px solid #1F2838; border-radius:6px; padding:6px 10px; color:#93C5FD; font-size:12px;"
        )
        agy_v.addWidget(self.lbl_agy_quota)
        agy_row = QHBoxLayout()
        agy_row.setSpacing(8)
        self.btn_agy_login = QPushButton("Đăng nhập Google")
        self.btn_agy_login.clicked.connect(lambda: self._run_agy_auth("login"))
        self.btn_agy_logout = QPushButton("Đổi tài khoản")
        self.btn_agy_logout.clicked.connect(lambda: self._run_agy_auth("logout"))
        self.btn_agy_check = QPushButton("Kiểm tra kết nối")
        self.btn_agy_check.clicked.connect(self._test_agy_connection)
        self.btn_agy_quota = QPushButton("Xem Quota %")
        self.btn_agy_quota.clicked.connect(lambda: self._refresh_agy_quota(manual=True))
        agy_row.addWidget(self.btn_agy_login)
        agy_row.addWidget(self.btn_agy_logout)
        agy_row.addWidget(self.btn_agy_check)
        agy_row.addWidget(self.btn_agy_quota)
        agy_row.addStretch()
        agy_v.addLayout(agy_row)
        l1.addWidget(self.agy_panel)

        # Panel B: Codex CLI
        self.codex_panel = QWidget()
        self.codex_panel.setObjectName("TransparentBox")
        cdx_v = QVBoxLayout(self.codex_panel)
        cdx_v.setContentsMargins(0, 4, 0, 0)
        cdx_v.setSpacing(8)
        self.lbl_codex_status = _lbl("", "SubtleHint")
        self.lbl_codex_status.setWordWrap(True)
        cdx_v.addWidget(self.lbl_codex_status)

        srv_row = QHBoxLayout()
        srv_row.setSpacing(8)
        srv_row.addWidget(_lbl("API đang chọn"))
        self.cmb_codex_provider = QComboBox()
        self._api_pool_records = self._local_api_pool_records(self.cfg)
        self._populate_api_pool_combo(
            self._api_pool_records,
            selected_id=str(self.cfg.get("api_pool_selected_id") or ""),
            selected_provider=str(self.cfg.get("codex_provider") or "xingchi"),
        )
        self.cmb_codex_provider.currentIndexChanged.connect(self._on_codex_provider_changed)
        srv_row.addWidget(self.cmb_codex_provider, 1)
        cdx_v.addLayout(srv_row)
        api_actions = QHBoxLayout()
        for label, action in (
            ("🔄 API Sheet", lambda: self._sync_api_pool_from_sheet(silent=False)),
            ("＋ Thêm API", self._add_api),
            ("Cập nhật model", self._update_api_models),
        ):
            button = QPushButton(label)
            button.clicked.connect(action)
            api_actions.addWidget(button)
        api_actions.addStretch()
        cdx_v.addLayout(api_actions)
        self._refresh_api_pool_status()

        self.ar_box = QWidget()
        self.ar_box.setObjectName("TransparentBox")
        ar_v = QVBoxLayout(self.ar_box)
        ar_v.setContentsMargins(0, 4, 0, 4)
        ar_v.setSpacing(6)
        ar_top = QHBoxLayout()
        ar_top.setSpacing(6)
        ar_top.addWidget(_lbl("Base URL:"))
        self.edt_ar_url = QLineEdit(str(self.cfg.get("agentrouter_base_url") or "https://agentrouter.org/v1"))
        ar_top.addWidget(self.edt_ar_url, 2)
        ar_top.addWidget(_lbl("Model:"))
        self.edt_ar_model = QLineEdit(str(self.cfg.get("agentrouter_model") or "deepseek-v4.1-flash"))
        self.edt_ar_model.setFixedWidth(140)
        ar_top.addWidget(self.edt_ar_model)
        ar_v.addLayout(ar_top)

        ar_key_hdr = QHBoxLayout()
        ar_key_hdr.addWidget(_lbl("API Keys AgentRouter (mỗi dòng 1 key — tự xoay vòng khi hết/lỗi):", "SubtleHint"))
        ar_key_hdr.addStretch()
        self.btn_toggle_ar_keys = QPushButton("Ẩn key")
        self.btn_toggle_ar_keys.setObjectName("QuickPct")
        self.btn_toggle_ar_keys.setCheckable(True)
        self.btn_toggle_ar_keys.setChecked(True)
        self.btn_toggle_ar_keys.toggled.connect(self._on_toggle_ar_keys_visibility)
        ar_key_hdr.addWidget(self.btn_toggle_ar_keys)
        ar_v.addLayout(ar_key_hdr)

        self.edt_ar_keys = QPlainTextEdit()
        self.edt_ar_keys.setFixedHeight(68)
        self.edt_ar_keys.setPlaceholderText("Dán danh sách key AgentRouter (mỗi dòng 1 key sk-...) rồi bấm Lưu API AgentRouter")
        existing_ar = [str(k).strip() for k in (self.cfg.get("agentrouter_api_keys") or []) if str(k).strip()]
        s_ar = str(self.cfg.get("agentrouter_api_key") or "").strip()
        if s_ar and s_ar not in existing_ar:
            existing_ar.insert(0, s_ar)
        self._ar_keys_raw: list[str] = existing_ar
        self._ar_keys_revealed: bool = True
        self._render_ar_keys_box()
        ar_v.addWidget(self.edt_ar_keys)

        ar_btn_row = QHBoxLayout()
        btn_save_ar = QPushButton("Lưu API AgentRouter")
        btn_save_ar.setObjectName("CopyAccentBtn")
        btn_save_ar.clicked.connect(self._save_agentrouter_settings)
        ar_btn_row.addWidget(btn_save_ar)
        ar_btn_row.addStretch()
        ar_v.addLayout(ar_btn_row)
        self.ar_box.setVisible(False)
        cdx_v.addWidget(self.ar_box)

        cdx_row = QHBoxLayout()
        cdx_row.setSpacing(8)
        self.btn_test_codex = QPushButton("Kiểm tra kết nối AI")
        self.btn_test_codex.clicked.connect(self._test_codex_cli)
        self.btn_install_codex = QPushButton("Tự cài Codex CLI")
        self.btn_install_codex.clicked.connect(lambda: self._install_cli_auto("codex"))
        btn_sync_now = QPushButton("Đồng bộ Cloud ngay")
        btn_sync_now.clicked.connect(lambda: self._run_cloud_sync(mode="pull", silent=False, force_cookie=False))
        cdx_row.addWidget(self.btn_test_codex)
        cdx_row.addWidget(self.btn_install_codex)
        cdx_row.addWidget(btn_sync_now)
        cdx_row.addStretch()
        cdx_v.addLayout(cdx_row)
        l1.addWidget(self.codex_panel)

        # Panel C: Custom OpenAI-compatible APIs (URL + API Key + Model)
        self.custom_panel = QWidget()
        self.custom_panel.setObjectName("TransparentBox")
        cust_v = QVBoxLayout(self.custom_panel)
        cust_v.setContentsMargins(0, 4, 0, 0)
        cust_v.setSpacing(8)
        self.lbl_custom_status = _lbl(
            "Thêm API OpenAI-compatible chỉ với URL + API Key + Model — dùng ngay để đổi AI.",
            "SubtleHint",
        )
        self.lbl_custom_status.setWordWrap(True)
        cust_v.addWidget(self.lbl_custom_status)

        cust_row = QHBoxLayout()
        cust_row.setSpacing(8)
        cust_row.addWidget(_lbl("API đang chọn:"))
        self.cmb_custom_provider = QComboBox()
        self.cmb_custom_provider.currentIndexChanged.connect(self._on_custom_provider_changed)
        cust_row.addWidget(self.cmb_custom_provider, 1)
        self.btn_add_custom = QPushButton("➕ Thêm API")
        self.btn_add_custom.setObjectName("CopyAccentBtn")
        self.btn_add_custom.clicked.connect(self._add_custom_provider)
        cust_row.addWidget(self.btn_add_custom)
        self.btn_edit_custom = QPushButton("Sửa")
        self.btn_edit_custom.clicked.connect(self._edit_custom_provider)
        cust_row.addWidget(self.btn_edit_custom)
        self.btn_test_custom = QPushButton("Test")
        self.btn_test_custom.clicked.connect(self._test_custom_provider)
        cust_row.addWidget(self.btn_test_custom)
        self.btn_del_custom = QPushButton("Xóa")
        self.btn_del_custom.setObjectName("DangerBtn")
        self.btn_del_custom.clicked.connect(self._delete_custom_provider)
        cust_row.addWidget(self.btn_del_custom)
        cust_v.addLayout(cust_row)

        self.lbl_custom_detail = _lbl("", "SubtleHint")
        self.lbl_custom_detail.setWordWrap(True)
        cust_v.addWidget(self.lbl_custom_detail)
        self._refresh_custom_provider_combo(
            select_id=cur_backend.split(":", 1)[1] if cur_backend.startswith("custom:") else ""
        )
        self.custom_panel.setVisible(False)
        l1.addWidget(self.custom_panel)

        ai_pref_row = QHBoxLayout()
        ai_pref_row.setSpacing(8)
        self.chk_ai_strict = QCheckBox("Strict")
        self.chk_ai_strict.setToolTip(
            "XingchiAPI thử các model trong cùng nhóm, kể cả khi bật Strict.\n"
            "Bật Strict để giới hạn trong AI đã chọn. Tắt Strict để dùng API dự phòng khi cần.\n"
            "Mất kết nối sẽ thử lại cùng AI trước. Lỗi định dạng JSON được sửa tại AI đang dùng."
        )
        from review_engine.ai_preflight import is_strict_mode
        self.chk_ai_strict.setChecked(is_strict_mode(self.cfg))
        self.chk_ai_strict.toggled.connect(self._on_ai_strict_toggled)
        self.lbl_ai_preflight = _lbl("AI: chưa kiểm tra — bấm Test hoặc chạy job.", "SubtleHint")
        self.lbl_ai_preflight.setWordWrap(True)
        self.lbl_ai_preflight.setMinimumWidth(80)
        self.lbl_ai_preflight.setToolTip("Kết quả kiểm tra thật AGY / AgentRouter / XingchiAPI / API tùy chỉnh (cập nhật khi bấm Test hoặc đổi AI).")
        ai_pref_row.addWidget(self.chk_ai_strict)
        ai_pref_row.addWidget(self.lbl_ai_preflight, 1)
        l1.addLayout(ai_pref_row)
        try:
            from review_engine.ai_preflight import cached_results
            _cached_ai = cached_results(self.cfg)
            if _cached_ai:
                self._update_ai_preflight_labels(_cached_ai)
        except Exception:
            pass

        self.ai_grp.idClicked.connect(self._on_ai_backend_toggled)
        initial_btn = 1 if cur_backend == "codex" else (2 if cur_backend.startswith("custom:") else 0)
        self._on_ai_backend_toggled(initial_btn, save_now=False)
        self._refresh_selected_ai_status(self.cfg)
        lay.addWidget(c1)

        # Bento Row 2 (2 Equal Columns): YouTube Cloud Cookie (Left) | CapCut Drafts Folder (Right)
        from core import cloud_sync as _cs

        _sync_url, _sync_sec, sync_owner = _cs.get_sync_settings(self.cfg)
        mid_row = QHBoxLayout()
        mid_row.setSpacing(12)

        c2, l2 = _make_card()
        ck_hdr = QHBoxLayout()
        ck_hdr.addWidget(_lbl("Cookie YouTube Dùng Chung (Cloud)", "SectionTitle"))
        ck_hdr.addStretch()
        ck_hdr.addWidget(_lbl("Máy:"))
        self.edt_sync_owner = QLineEdit(sync_owner)
        self.edt_sync_owner.setFixedWidth(135)
        ck_hdr.addWidget(self.edt_sync_owner)
        l2.addLayout(ck_hdr)

        self.lbl_ff_status = _lbl("", "SubtleHint")
        l2.addWidget(self.lbl_ff_status)

        ff_lay = QHBoxLayout()
        ff_lay.setSpacing(6)
        self.btn_grab_ff = QPushButton("Lấy Cookie mới")
        self.btn_grab_ff.clicked.connect(lambda: self._run_firefox_cookie_grab(reset_profile=True))
        self.btn_sync_rot_ck = QPushButton("Đổi Cookie")
        self.btn_sync_rot_ck.setToolTip("Đánh dấu cookie hiện tại đã chết trên Cloud và lấy cookie sống của máy khác.")
        self.btn_sync_rot_ck.clicked.connect(lambda: self._run_cloud_sync(mode="rotate_cookie", silent=False))
        btn_test_ff = QPushButton("Test")
        btn_test_ff.clicked.connect(self._test_firefox_cookie)
        btn_del_ff = QPushButton("Xóa")
        btn_del_ff.setObjectName("DangerBtn")
        btn_del_ff.clicked.connect(self._clear_firefox_cookie)
        ff_lay.addWidget(self.btn_grab_ff)
        ff_lay.addWidget(self.btn_sync_rot_ck)
        ff_lay.addWidget(btn_test_ff)
        ff_lay.addWidget(btn_del_ff)
        ff_lay.addStretch()
        l2.addLayout(ff_lay)
        l2.addStretch()

        c3, l3 = _make_card()
        l3.addWidget(_lbl("Thư Mục Dự Án CapCut PC", "SectionTitle"))
        self.edt_cc_dir = QLineEdit(str(self.cfg.get("capcut_drafts_dir") or default_capcut_drafts_dir()))
        l3.addWidget(self.edt_cc_dir)
        cc_row = QHBoxLayout()
        cc_row.setSpacing(6)
        self.btn_cc_scan = QPushButton("Quét toàn PC")
        self.btn_cc_scan.clicked.connect(self._scan_capcut_folders)
        btn_cc_browse = QPushButton("Chọn thư mục...")
        btn_cc_browse.clicked.connect(self._pick_capcut_dir)
        btn_cc_open = QPushButton("Mở thư mục")
        btn_cc_open.clicked.connect(self._open_capcut_dir)
        cc_row.addWidget(self.btn_cc_scan)
        cc_row.addWidget(btn_cc_browse)
        cc_row.addWidget(btn_cc_open)
        cc_row.addStretch()
        l3.addLayout(cc_row)
        self.lbl_cc_status = _lbl("Bấm 'Quét toàn PC' để tự tìm thư mục chứa project CapCut trên mọi ổ đĩa.", "SubtleHint")
        l3.addWidget(self.lbl_cc_status)
        l3.addStretch()

        mid_row.addWidget(c2, 1)
        mid_row.addWidget(c3, 1)
        lay.addLayout(mid_row)

        # Bento Row 3 (Full Width): Disk Storage & Isolated Ghost Danger Action
        c4, l4 = _make_card()
        l4.addWidget(_lbl("Dung Lượng Lưu Trữ & Dọn Dẹp Ổ Đĩa", "SectionTitle"))
        self.lbl_disk_usage = _lbl("Đang tính dung lượng temp/ và output/...", "SubtleHint")
        l4.addWidget(self.lbl_disk_usage)
        cln_row = QHBoxLayout()
        cln_row.setSpacing(8)
        btn_scan_disk = QPushButton("↻ Quét dung lượng")
        btn_scan_disk.clicked.connect(self._refresh_disk_usage)
        btn_clean_temp = QPushButton("Xóa file tạm (temp/)")
        btn_clean_temp.clicked.connect(lambda: self._cleanup_storage("temp"))
        btn_clean_output = QPushButton("Xóa video cũ (output/)")
        btn_clean_output.clicked.connect(lambda: self._cleanup_storage("output"))
        btn_clean_all = QPushButton("Dọn SẠCH TẤT CẢ (temp + output + lịch sử)")
        btn_clean_all.setObjectName("DangerBtn")
        btn_clean_all.clicked.connect(lambda: self._cleanup_storage("all"))
        cln_row.addWidget(btn_scan_disk)
        cln_row.addWidget(btn_clean_temp)
        cln_row.addWidget(btn_clean_output)
        cln_row.addStretch()
        cln_row.addWidget(btn_clean_all)
        l4.addLayout(cln_row)
        lay.addWidget(c4)
        lay.addStretch()
        QTimer.singleShot(800, self._refresh_disk_usage)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        scroll.setWidget(page)
        w_lay.addWidget(scroll, 1)

        # Sticky Save Footer outside QScrollArea
        footer = QFrame()
        footer.setObjectName("StickyFooter")
        f_lay = QHBoxLayout(footer)
        f_lay.setContentsMargins(20, 10, 20, 10)
        lbl_f3 = _lbl("Cài đặt hệ thống được lưu cục bộ an toàn vào config.json.", "SubtleHint")
        lbl_f3.setWordWrap(False)
        f_lay.addWidget(lbl_f3)
        f_lay.addStretch()
        btn_save = QPushButton("Lưu Cài Đặt")
        btn_save.setObjectName("PrimaryBtn")
        btn_save.setFixedWidth(170)
        btn_save.clicked.connect(self._save_settings)
        f_lay.addWidget(btn_save)
        w_lay.addWidget(footer)
        return wrapper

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

    def _current_voice_provider(self) -> str:
        if hasattr(self, "vprov_grp") and self.vprov_grp.checkedId() == 1:
            return "gptsovits"
        return "capcut"

    def _on_voice_provider_changed(self):
        self._populate_voice_combo()
        self._refresh_active_cfg_summary()

    def _open_gptsovits_manager(self):
        from studios.gptsovits_voice_studio import GPTSoVITSVoiceStudioDialog

        cur_url = str(self.cfg.get("gptsovits_api_url") or "http://127.0.0.1:9880")
        cur_dir = str(self.cfg.get("gptsovits_dir") or "")
        dlg = GPTSoVITSVoiceStudioDialog(api_url=cur_url, gptsovits_dir=cur_dir, parent=self)
        if dlg.exec():
            self.cfg = load_config()
            self.cfg["gptsovits_api_url"] = dlg.get_api_url()
            self.cfg["gptsovits_dir"] = dlg.get_gptsovits_dir()
            save_config(self.cfg)
        self._populate_voice_combo()
        self._refresh_active_cfg_summary()

    def _populate_voice_combo(self):
        if not hasattr(self, "cmb_voice"):
            return
        prov = self._current_voice_provider()
        is_gsv = prov == "gptsovits"
        is_cond = self._current_work_mode() == "condense"

        if hasattr(self, "w_ai_voice_row"):
            self.w_ai_voice_row.setVisible(not is_gsv)
        if hasattr(self, "btn_manage_gsv"):
            self.btn_manage_gsv.setVisible(is_gsv)
            self.btn_manage_gsv.setEnabled(not is_cond)

        self.cmb_voice.blockSignals(True)
        self.cmb_voice.clear()
        if is_gsv:
            from core.gptsovits_voices import list_gptsovits_voices

            gsv_voices = list_gptsovits_voices()
            saved_gsv = str(self.cfg.get("default_gptsovits_voice_id") or "").strip()
            match_idx = 0
            for i, v in enumerate(gsv_voices):
                tag = "✅" if v["ready"] else ("☁️ Drive" if v["drive_url"] else "⚠️")
                self.cmb_voice.addItem(f"{tag} {v['name']}  [{v['language']}]", v["id"])
                if saved_gsv and v["id"] == saved_gsv:
                    match_idx = i
            if not gsv_voices:
                self.cmb_voice.addItem("(Chưa có giọng — bấm '⚙️ Kho giọng' để thêm)", "")
            else:
                self.cmb_voice.setCurrentIndex(match_idx)
            self.cmb_voice.setEnabled(not is_cond)
            self.btn_preview.setEnabled((not is_cond) and bool(gsv_voices))
        else:
            loc = self.cmb_country.currentData() or "en-US"
            voices = list_capcut_voices(locale=loc)
            saved_vid = str(self.cfg.get("default_voice_id") or "").strip()
            match_idx = 0
            for i, v in enumerate(voices):
                self.cmb_voice.addItem(f"{v['name']}  ({v['id']})", v["id"])
                if saved_vid and v["id"] == saved_vid:
                    match_idx = i
            if not voices:
                self.cmb_voice.addItem("(Không có giọng CapCut)", "")
            else:
                self.cmb_voice.setCurrentIndex(match_idx)
            manual_ok = (not is_cond) and (not self.chk_ai_voice.isChecked())
            self.cmb_voice.setEnabled(manual_ok)
            self.btn_preview.setEnabled(manual_ok)
        self.cmb_voice.blockSignals(False)

    def _on_country_changed(self):
        self._populate_voice_combo()
        self._refresh_active_cfg_summary()

    def _toggle_manual_voice(self, ai_checked: bool):
        if self._current_voice_provider() == "gptsovits":
            return
        is_cond = self._current_work_mode() == "condense"
        self.cmb_voice.setEnabled((not is_cond) and (not ai_checked))
        self.btn_preview.setEnabled((not is_cond) and (not ai_checked))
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

    def _current_work_mode(self) -> str:
        if hasattr(self, "work_mode_grp"):
            cid = self.work_mode_grp.checkedId()
            if cid == 1:
                return "condense"
            if cid == 2:
                return "documentary"
        return "review"

    def _on_work_mode_clicked(self, btn_id: int):
        new_mode = "condense" if btn_id == 1 else ("documentary" if btn_id == 2 else "review")
        old_mode = getattr(self, "_active_work_mode", "review")
        if new_mode == old_mode:
            return
        # Save outgoing mode's independent parameters first (never clobber Review <-> Condense!)
        self.cfg = load_config()
        profs = dict(self.cfg.get("mode_profiles") or {})
        old_p = dict(profs.get(old_mode) or {})
        old_p["pct"] = int(self.spn_pct.value())
        if old_mode == "review" and hasattr(self, "hook_grp"):
            h_i = max(0, self.hook_grp.checkedId())
            old_p["hook"] = self._hook_values[h_i] if h_i < len(self._hook_values) else "start_and_middle"
        elif old_mode == "condense" and hasattr(self, "cmb_condense_sub"):
            old_p["subtitle_mode"] = str(self.cmb_condense_sub.currentData() or "original")
        profs[old_mode] = old_p
        self.cfg["mode_profiles"] = profs
        self.cfg["default_work_mode"] = new_mode
        save_config(self.cfg)

        self._active_work_mode = new_mode
        self._sync_work_mode_ui(initial=False)

    def _sync_work_mode_ui(self, initial: bool = False):
        mode = self._current_work_mode()
        is_cond = (mode == "condense")
        profs = dict(self.cfg.get("mode_profiles") or {})

        # Update quick % preset buttons cleanly for each mode
        presets = (30, 40, 50, 65) if is_cond else (15, 25, 40, 50)
        for btn, pval in zip(getattr(self, "_pct_preset_btns", []), presets):
            btn._pct_val = pval
            btn.setText(f"{pval}%")

        # Restore target mode's saved % (default 50% for Condense, saved default_duration_percent for Review)
        if is_cond:
            cond_prof = dict(profs.get("condense") or {})
            target_pct = int(cond_prof.get("pct") or 50)
            sub_val = str(cond_prof.get("subtitle_mode") or "original")
            if hasattr(self, "cmb_condense_sub"):
                idx_s = self.cmb_condense_sub.findData(sub_val)
                self.cmb_condense_sub.blockSignals(True)
                self.cmb_condense_sub.setCurrentIndex(idx_s if idx_s >= 0 else 0)
                self.cmb_condense_sub.blockSignals(False)
        else:
            rev_prof = dict(profs.get("review") or {})
            target_pct = int(rev_prof.get("pct") or self.cfg.get("default_duration_percent", 25))
            if hasattr(self, "hook_grp") and rev_prof.get("hook") in self._hook_values:
                h_idx = self._hook_values.index(rev_prof["hook"])
                btn_h = self.hook_grp.button(h_idx)
                if btn_h:
                    btn_h.setChecked(True)

        if hasattr(self, "spn_pct"):
            self.spn_pct.blockSignals(True)
            self.spn_pct.setValue(target_pct)
            self.spn_pct.blockSignals(False)

        if hasattr(self, "condense_sub_widget"):
            self.condense_sub_widget.setVisible(is_cond)

        if hasattr(self, "src_input"):
            if is_cond:
                self.src_input.setPlaceholderText(
                    "• Dán 1 link YouTube/TikTok → Thu gọn giữ nguyên tiếng gốc (cắt mảng dài, đủ Mở–Thân–Kết, 0 băm nhỏ!)\n"
                    "• Dán từ 2 link trở lên → Cắt khúc hay nhất của từng clip nối liền (giữ nguyên tiếng gốc)!"
                )
            else:
                self.src_input.setPlaceholderText(
                    "• Dán 1 link YouTube → làm 1 video review kể chuyện riêng\n"
                    "• Dán từ 2 link trở lên (mỗi dòng 1 link) → tự động gộp tinh hoa tất cả thành 1 video tổng hợp!"
                )

        # Toggle Voice & Hook controls on Page 2 without shifting card positions
        if hasattr(self, "lbl_voice_condense_note"):
            self.lbl_voice_condense_note.setVisible(is_cond)
        if hasattr(self, "vprov_grp"):
            for b in self.vprov_grp.buttons():
                b.setEnabled(not is_cond)
        if hasattr(self, "chk_ai_voice"):
            self.chk_ai_voice.setEnabled(not is_cond)
        self._populate_voice_combo()
        if hasattr(self, "hook_grp"):
            for b in self.hook_grp.buttons():
                b.setEnabled(not is_cond)
        if hasattr(self, "lbl_hook_condense_note"):
            self.lbl_hook_condense_note.setVisible(is_cond)

        self._refresh_active_cfg_summary()

    def _jump_to_video_config(self):
        if hasattr(self, "btn_nav_cfg"):
            self.btn_nav_cfg.setChecked(True)
        if hasattr(self, "pages"):
            self.pages.setCurrentIndex(1)

    def _on_src_input_changed(self):
        if hasattr(self, "_links_save_timer"):
            self._links_save_timer.start()
        self._update_link_counter_badge()

    _VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".m4v", ".ts", ".wmv"}

    @classmethod
    def _parse_valid_sources(cls, raw_text: str) -> tuple[list[str], list[str]]:
        """Filter `Nguồn Video` lines into `(valid_sources, invalid_lines)`.

        Accepts only clean HTTP(S) URLs or existing local video files so pasted logs / plain text
        are automatically blocked instead of becoming `[Gộp 100 video]` errors.
        """
        valid: list[str] = []
        invalid: list[str] = []
        seen: set[str] = set()
        for raw_ln in (raw_text or "").splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            cand = ln.strip('"').strip("'").strip()
            low = cand.lower()
            is_url = (
                (low.startswith("http://") or low.startswith("https://") or low.startswith("www."))
                and not any(ch.isspace() for ch in cand)
                and "." in cand
            )
            if is_url:
                url = f"https://{cand}" if low.startswith("www.") else cand
                if url not in seen:
                    seen.add(url)
                    valid.append(url)
                continue
            # Check existing local video file (guard against overly long / invalid path strings)
            is_local_vid = False
            if len(cand) <= 320 and not any(ch in cand for ch in ("\r", "\n", "\x00")):
                try:
                    p = Path(cand)
                    if p.suffix.lower() in cls._VIDEO_EXTS and p.is_file():
                        is_local_vid = True
                except OSError:
                    is_local_vid = False
            if is_local_vid:
                if cand not in seen:
                    seen.add(cand)
                    valid.append(cand)
            else:
                invalid.append(ln)
        return valid, invalid

    def _update_link_counter_badge(self):
        if not hasattr(self, "lbl_link_counter") or not hasattr(self, "src_input"):
            return
        compact = bool(getattr(self, "_left_pane_compact", False))
        valid, invalid = self._parse_valid_sources(self.src_input.toPlainText())
        n = len(valid)
        n_bad = len(invalid)
        if n == 0 and n_bad > 0:
            self.lbl_link_counter.setText(f"⚠️ {n_bad} dòng lỗi" if compact else f"⚠️ Chặn {n_bad} dòng không phải link/video")
        elif n == 0:
            self.lbl_link_counter.setText("0 link" if compact else "Chưa dán link")
        elif n == 1:
            suffix = f" · bỏ {n_bad} rác" if n_bad > 0 else ""
            self.lbl_link_counter.setText((f"1 link{suffix}") if compact else (f"1 link · Làm riêng{suffix}"))
        else:
            suffix = f" · bỏ {n_bad} rác" if n_bad > 0 else ""
            self.lbl_link_counter.setText((f"{n} link · Gộp{suffix}") if compact else (f"{n} link · Tự gộp tổng hợp{suffix}"))

    def _sync_responsive_compact_labels(self):
        if not hasattr(self, "main_splitter"):
            return
        sizes = self.main_splitter.sizes()
        avail = max(600, self.width() - 240)
        left_w = sizes[0] if len(sizes) == 2 and sizes[0] > 60 else int(avail * 0.45)
        right_w = sizes[1] if len(sizes) == 2 and sizes[1] > 60 else int(avail * 0.55)

        left_compact = left_w < 500
        right_compact = right_w < 540
        self._left_pane_compact = left_compact

        if hasattr(self, "btn_mode_review"):
            self.btn_mode_review.setText("🎙️ Review AI" if left_compact else "🎙️ Review Kể Chuyện (Giọng AI)")
        if hasattr(self, "btn_mode_condense"):
            self.btn_mode_condense.setText("✂️ Thu Gọn" if left_compact else "✂️ Thu Gọn Gốc")
        if hasattr(self, "btn_mode_doc"):
            self.btn_mode_doc.setText("🎬 Phóng Sự" if left_compact else "🎬 Phóng Sự 50/50")
        if hasattr(self, "lbl_src_hdr"):
            self.lbl_src_hdr.setText("Nguồn Video" if left_compact else "Nguồn Video (YouTube / TikTok / Local)")
        if hasattr(self, "lbl_q_hdr"):
            self.lbl_q_hdr.setText("Hàng Đợi" if right_compact else "Danh Sách Render")
        if hasattr(self, "btn_run_q"):
            self.btn_run_q.setText("Chạy" if right_compact else "▶ Chạy chờ")
        if hasattr(self, "btn_retry_q"):
            self.btn_retry_q.setText("Lại" if right_compact else "↻ Chạy lại")
        self._right_pane_compact = right_compact
        self._update_delete_btn_label()

        step_texts = (
            ("1. Tải", "2. Cảnh", "3. Kịch bản", "4. Sub", "5. Xuất")
            if right_compact
            else ("1. Tải nguồn", "2. Tách cảnh", "3. Kịch bản AI", "4. Giọng & Sub", "5. Xuất CapCut")
        )
        for sp, stxt in zip(getattr(self, "_step_pills", []), step_texts):
            sp.setText(stxt)

        self._update_link_counter_badge()

    def showEvent(self, event):
        super().showEvent(event)
        self._apply_win32_hwnd_icon()

    def _apply_win32_hwnd_icon(self):
        """Force native Win32 WM_SETICON + GCLP_HICON so Windows 11 Taskbar never falls back to generic white box."""
        if os.name != "nt" or getattr(self, "_win32_hicons", None):
            return
        ico_p = PROJECT_ROOT / "assets" / "app_icon.ico"
        if not ico_p.is_file():
            return
        try:
            import ctypes

            hwnd = int(self.winId())
            user32 = ctypes.windll.user32
            h_big = user32.LoadImageW(0, str(ico_p.resolve()), 1, 256, 256, 0x00000010)
            h_sml = user32.LoadImageW(0, str(ico_p.resolve()), 1, 32, 32, 0x00000010)
            if h_big:
                user32.SendMessageW(hwnd, 0x0080, 1, h_big)   # WM_SETICON, ICON_BIG
                user32.SetClassLongPtrW(hwnd, -14, h_big)     # GCLP_HICON
                self._win32_hicons.append(h_big)
            if h_sml:
                user32.SendMessageW(hwnd, 0x0080, 0, h_sml)   # WM_SETICON, ICON_SMALL
                user32.SetClassLongPtrW(hwnd, -34, h_sml)     # GCLP_HICONSM
                self._win32_hicons.append(h_sml)
        except Exception:
            pass

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._sync_responsive_compact_labels()

    def _toggle_log_panel(self, force_expand: bool = False):
        if force_expand:
            self._log_collapsed = False
        else:
            self._log_collapsed = not getattr(self, "_log_collapsed", False)
        collapsed = self._log_collapsed
        if hasattr(self, "log_view"):
            self.log_view.setVisible(not collapsed)
        if hasattr(self, "btn_toggle_log"):
            self.btn_toggle_log.setText("Mở rộng Log" if collapsed else "Thu gọn Log")
        if hasattr(self, "right_splitter"):
            tot = max(320, sum(self.right_splitter.sizes()))
            if collapsed:
                self.right_splitter.setSizes([max(200, tot - 125), 125])
            else:
                self.right_splitter.setSizes([int(tot * 0.60), int(tot * 0.40)])

    def _set_stepper_stage(self, active_idx: int, all_done: bool = False):
        for i, sp in enumerate(getattr(self, "_step_pills", [])):
            if all_done or (active_idx >= 0 and i < active_idx):
                state = "done"
            elif i == active_idx:
                state = "active"
            else:
                state = "idle"
            if sp.property("stepState") != state:
                sp.setProperty("stepState", state)
                sp.style().unpolish(sp)
                sp.style().polish(sp)
                sp.update()

    def _advance_stepper_from_text(self, msg: str):
        m = msg.lower()
        if "hoàn tất" in m and ("✅" in msg or "dự án capcut" in m):
            self._set_stepper_stage(-1, all_done=True)
        elif any(k in m for k in ("capcut", "ghép video", "xuất mp4", "condenserenderer", "beatlockededitor")):
            self._set_stepper_stage(4)
        elif any(k in m for k in ("voice", "giọng đọc", "tổng hợp giọng", "phụ đề", "sub", "whisperx", "ass")):
            self._set_stepper_stage(3)
        elif any(k in m for k in ("pass 1", "pass 2", "pass 3", "kịch bản", "storyteller", "smartcondenser", "thu gọn")):
            self._set_stepper_stage(2)
        elif any(k in m for k in ("shotindexer", "atomic shots", "tách 100% cảnh", "pyscenedetect", "whisper")):
            self._set_stepper_stage(1)
        elif any(k in m for k in ("đang tải video", "tải 1/", "[tải hd]", "tạo proxy 360p", "tự gom cùng kênh")):
            self._set_stepper_stage(0)

    def _restore_workspace_splitters(self):
        try:
            qs = QSettings("ReviewVideoPro", "StudioLayoutV3")
            for attr, key, defaults in (
                ("main_splitter", "main_sizes", [430, 610]),
                ("right_splitter", "right_sizes", [420, 230]),
            ):
                sp = getattr(self, attr, None)
                if sp is None:
                    continue
                raw = qs.value(key)
                sizes = [int(x) for x in raw] if isinstance(raw, (list, tuple)) and len(raw) == 2 else []
                if len(sizes) == 2 and all(sz >= 130 for sz in sizes):
                    sp.setSizes(sizes)
                else:
                    sp.setSizes(defaults)
            self._sync_responsive_compact_labels()
        except Exception:
            pass

    def _save_workspace_splitters(self):
        try:
            qs = QSettings("ReviewVideoPro", "StudioLayoutV3")
            for attr, key in (
                ("main_splitter", "main_sizes"),
                ("right_splitter", "right_sizes"),
            ):
                sp = getattr(self, attr, None)
                if sp is not None:
                    sizes = sp.sizes()
                    if len(sizes) == 2 and all(sz >= 100 for sz in sizes):
                        qs.setValue(key, sizes)
        except Exception:
            pass

    @staticmethod
    def _set_btn_active(btn: QPushButton, active: bool):
        val = "true" if active else "false"
        if btn.property("active") != val:
            btn.setProperty("active", val)
            btn.style().unpolish(btn)
            btn.style().polish(btn)
            btn.update()

    def _sync_preset_highlights(self):
        if hasattr(self, "spn_pct"):
            cur_pct = int(self.spn_pct.value())
            for pb in getattr(self, "_pct_preset_btns", []):
                self._set_btn_active(pb, int(getattr(pb, "_pct_val", -1)) == cur_pct)
        if hasattr(self, "spn_auto_extra"):
            cur_ex = int(self.spn_auto_extra.value())
            for ex_v, eb in getattr(self, "_extra_preset_btns", []):
                self._set_btn_active(eb, int(ex_v) == cur_ex)
        if hasattr(self, "spn_parts"):
            cur_pt = int(self.spn_parts.value())
            for pt_v, ptb in getattr(self, "_part_preset_btns", []):
                self._set_btn_active(ptb, int(pt_v) == cur_pt)
        if hasattr(self, "spn_speed"):
            cur_spd = round(float(self.spn_speed.value()), 2)
            for sv, sb in getattr(self, "_spd_preset_btns", []):
                self._set_btn_active(sb, abs(float(sv) - cur_spd) < 0.005)
        if hasattr(self, "spn_vol"):
            cur_vol = int(self.spn_vol.value())
            for vv, vb in getattr(self, "_vol_preset_btns", []):
                self._set_btn_active(vb, int(vv) == cur_vol)

    def _refresh_active_cfg_summary(self):
        self._sync_preset_highlights()
        if not hasattr(self, "lbl_active_cfg") or not hasattr(self, "hook_grp") or not hasattr(self, "spn_speed"):
            return
        is_cond = (self._current_work_mode() == "condense")
        loc = self.cmb_country.currentData() or "en-US"
        pct = self.spn_pct.value()
        spd = self.spn_speed.value()
        vol = self.spn_vol.value()
        use_custom_frame = hasattr(self, "chk_pause_frame") and self.chk_pause_frame.isChecked()
        fr = self.frame_transform.get("ratio", "16:9") if use_custom_frame else "Khung Gốc"
        cur_be = self._current_ai_backend()
        if cur_be == "codex":
            ai_lbl = self.cmb_codex_provider.currentText() if hasattr(self, "cmb_codex_provider") else "API / Model"
            if hasattr(self, "lbl_sb_agy"):
                self.lbl_sb_agy.setText(f"● AI: {ai_lbl}")
                self.lbl_sb_agy.setStyleSheet("color: #38BDF8; font-size: 11.5px; font-weight: 600;")
        elif cur_be.startswith("custom:"):
            from review_engine.ai_preflight import provider_label
            ai_lbl = provider_label(cur_be)
            if hasattr(self, "lbl_sb_agy"):
                self.lbl_sb_agy.setText(f"● AI: {ai_lbl}")
                self.lbl_sb_agy.setStyleSheet("color: #F472B6; font-size: 11.5px; font-weight: 600;")
        else:
            sel_agy = (
                str(self.cmb_agy_model.currentData() or "").strip()
                if hasattr(self, "cmb_agy_model")
                else str(self.cfg.get("agy_preferred_model") or "auto:hydrogen")
            )
            ai_lbl = AntigravityProcessor.describe_selected_model(sel_agy)
            if hasattr(self, "lbl_sb_agy"):
                agy_ok = bool(AntigravityProcessor.executable())
                self.lbl_sb_agy.setText(f"● AI: {ai_lbl}" if agy_ok else "● AI: AGY chưa cài")
                self.lbl_sb_agy.setStyleSheet(
                    f"color: {'#34D399' if agy_ok else '#F87171'}; font-size: 11.5px; font-weight: 600;"
                )
        if hasattr(self, "lbl_frame_summary"):
            if use_custom_frame:
                self.lbl_frame_summary.setText(f"Khung hình: {format_frame_summary(self.frame_transform)}")
            else:
                self.lbl_frame_summary.setText("Khung hình: Giữ nguyên khung gốc của video (tích ô trên để chỉnh)")
        extra_n = self.spn_auto_extra.value() if hasattr(self, "spn_auto_extra") else 0
        extra_txt = f"  •  +{extra_n} cùng kênh" if extra_n > 0 else ""
        part_n = self.spn_parts.value() if hasattr(self, "spn_parts") else 0
        part_txt = f"  •  Chia {part_n} Part" if part_n >= 2 else ""
        mir_txt = "  •  Lật gương" if (hasattr(self, "chk_random_mirror") and self.chk_random_mirror.isChecked()) else ""
        mq_txt = "  •  Max AI" if (hasattr(self, "chk_max_quality_ai") and self.chk_max_quality_ai.isChecked()) else ""
        is_cc = (self.out_grp.checkedId() == 1)
        is_fast_cc = is_cc and hasattr(self, "chk_skip_mp4") and self.chk_skip_mp4.isChecked()
        o_txt = "⚡ Chỉ CapCut PC" if is_fast_cc else ("CapCut PC" if is_cc else "MP4")

        if is_cond:
            sub_lbl = {
                "original": "Sub Gốc",
                "translate": f"Dịch Sub ({loc})",
                "off": "Tắt Sub",
            }.get(str(self.cmb_condense_sub.currentData() if hasattr(self, "cmb_condense_sub") else "original"), "Sub Gốc")
            self.lbl_active_cfg.setStyleSheet("color: #6EE7B7; font-size: 12px; font-weight: 600; padding-left: 6px;")
            self.lbl_active_cfg.setText(
                f"✂️ Thu Gọn Gốc  •  {ai_lbl}{mq_txt}  •  Giữ {pct}%{extra_txt}{part_txt}  •  {sub_lbl}  •  {fr}{mir_txt}  •  {spd:.2f}x / {vol}%  •  {o_txt}"
            )
        else:
            vprov = self._current_voice_provider()
            if vprov == "gptsovits":
                v_name = (self.cmb_voice.currentText().split("  [")[0] or "Chưa chọn").strip()
                v_txt = f"🧬 GPT-SoVITS: {v_name}"
            else:
                v_txt = "AI Tự Chọn Giọng" if self.chk_ai_voice.isChecked() else (self.cmb_voice.currentText().split("  (")[0] or "Thủ công")
            h_idx = max(0, self.hook_grp.checkedId())
            h_txt = self._hook_labels[h_idx] if h_idx < len(self._hook_labels) else "Đầu + Giữa"
            is_doc = (self._current_work_mode() == "documentary")
            mode_badge = "🎬 Phóng Sự 50/50" if is_doc else "🎙️ Review AI"
            self.lbl_active_cfg.setStyleSheet(
                "color: #93C5FD; font-size: 12px; font-weight: 600; padding-left: 6px;"
                if is_doc
                else "color: #CBD5E1; font-size: 12px; font-weight: 600; padding-left: 6px;"
            )
            self.lbl_active_cfg.setText(
                f"{mode_badge}  •  {ai_lbl}{mq_txt}  •  {loc}  •  {pct}%{extra_txt}{part_txt}  •  {fr}{mir_txt}  •  {v_txt}  •  Hook: {h_txt}  •  {spd:.2f}x / {vol}%  •  {o_txt}"
            )

    def _on_quick_run_param_changed(self):
        try:
            self.cfg = load_config()
            wmode = self._current_work_mode()
            profs = dict(self.cfg.get("mode_profiles") or {})
            mp = dict(profs.get(wmode) or {})
            if hasattr(self, "spn_pct"):
                mp["pct"] = int(self.spn_pct.value())
                if wmode == "review":
                    self.cfg["default_duration_percent"] = int(self.spn_pct.value())
            if wmode == "condense" and hasattr(self, "cmb_condense_sub"):
                mp["subtitle_mode"] = str(self.cmb_condense_sub.currentData() or "original")
            profs[wmode] = mp
            self.cfg["mode_profiles"] = profs
            self.cfg["default_work_mode"] = wmode
            if hasattr(self, "spn_auto_extra"):
                self.cfg["default_auto_channel_extra_count"] = int(self.spn_auto_extra.value())
            if hasattr(self, "spn_parts"):
                self.cfg["default_split_parts"] = int(self.spn_parts.value())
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
        wmode = self._current_work_mode()
        self.cfg["default_work_mode"] = wmode
        profs = dict(self.cfg.get("mode_profiles") or {})
        mp = dict(profs.get(wmode) or {})
        mp["pct"] = int(self.spn_pct.value())
        if wmode == "review":
            mp["hook"] = self._hook_values[h_idx]
            self.cfg["default_duration_percent"] = int(self.spn_pct.value())
            self.cfg["default_hook_placement"] = self._hook_values[h_idx]
        elif hasattr(self, "cmb_condense_sub"):
            mp["subtitle_mode"] = str(self.cmb_condense_sub.currentData() or "original")
        profs[wmode] = mp
        self.cfg["mode_profiles"] = profs
        self.cfg["default_auto_channel_extra_count"] = int(self.spn_auto_extra.value())
        if hasattr(self, "spn_parts"):
            self.cfg["default_split_parts"] = int(self.spn_parts.value())
        vprov = self._current_voice_provider()
        self.cfg["default_voice_provider"] = vprov
        self.cfg["default_auto_voice"] = self.chk_ai_voice.isChecked()
        if vprov == "gptsovits":
            self.cfg["default_gptsovits_voice_id"] = str(self.cmb_voice.currentData() or "").strip()
        else:
            self.cfg["default_voice_id"] = str(self.cmb_voice.currentData() or "").strip()
        self.cfg["default_output_mode"] = "capcut_draft" if self.out_grp.checkedId() == 1 else "render_form"
        self.cfg["default_skip_master_mp4"] = self.chk_skip_mp4.isChecked() if hasattr(self, "chk_skip_mp4") else False
        self.cfg["default_final_speed"] = round(float(self.spn_speed.value()), 2)
        self.cfg["default_final_volume_pct"] = int(self.spn_vol.value())
        self.cfg["default_keep_original_audio"] = self.chk_keep_orig_audio.isChecked() if hasattr(self, "chk_keep_orig_audio") else False
        self.cfg["default_original_audio_volume_pct"] = int(self.spn_orig_vol.value()) if hasattr(self, "spn_orig_vol") else 15
        self.cfg["default_frame_transform"] = self.frame_transform
        self.cfg["default_pause_for_frame_edit"] = self.chk_pause_frame.isChecked()
        self.cfg["default_random_mirror"] = self.chk_random_mirror.isChecked() if hasattr(self, "chk_random_mirror") else False
        self.cfg["max_quality_ai"] = self.chk_max_quality_ai.isChecked() if hasattr(self, "chk_max_quality_ai") else False
        save_config(self.cfg)
        # Sync updated voice settings onto all pending jobs in queue so already-added links pick up the new voice!
        if hasattr(self, "job_queue") and self.job_queue is not None:
            try:
                cur_vid = (
                    str(self.cmb_voice.currentData() or "").strip()
                    if vprov == "gptsovits"
                    else ("" if self.chk_ai_voice.isChecked() else str(self.cmb_voice.currentData() or "").strip())
                )
                changed_q = False
                for _j in self.job_queue.list_jobs():
                    if str(_j.get("status") or "").lower() in ("pending", "queued"):
                        _sn = dict(_j.get("config_snapshot") or {})
                        _sn["voice_provider"] = vprov
                        _sn["auto_voice_by_ai"] = False if vprov == "gptsovits" else self.chk_ai_voice.isChecked()
                        _sn["voice_id"] = cur_vid
                        _j["config_snapshot"] = _sn
                        changed_q = True
                if changed_q:
                    self.job_queue._save()
            except Exception:
                pass
        self._refresh_active_cfg_summary()
        if not silent:
            QMessageBox.information(self, "Đã lưu", "✅ Đã lưu cấu hình video, giọng đọc & khung hình mặc định.")

    def closeEvent(self, event):
        try:
            self._persist_input_links()
            self._save_workspace_splitters()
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
            if self._current_voice_provider() == "gptsovits":
                QMessageBox.information(self, "Chưa có giọng", "Hãy bấm '⚙️ Kho giọng' để thêm gói giọng GPT-SoVITS trước.")
            return
        loc = self.cmb_country.currentData() or "en-US"
        prov = self._current_voice_provider()
        gsv_url = str(self.cfg.get("gptsovits_api_url") or "http://127.0.0.1:9880")
        self.btn_preview.setEnabled(False)
        self.btn_preview.setText("⏳...")
        self.preview_worker = VoicePreviewWorker(vid, loc, provider=prov, gptsovits_url=gsv_url)
        self.preview_worker.finished_ok.connect(self._on_preview_ok)
        self.preview_worker.failed.connect(self._on_preview_err)
        self.preview_worker.start()

    def _on_preview_ok(self, wav_path: str):
        can_prev = (self._current_voice_provider() == "gptsovits") or (not self.chk_ai_voice.isChecked())
        self.btn_preview.setEnabled(can_prev)
        self.btn_preview.setText("▶ Nghe thử")
        try:
            import winsound
            winsound.PlaySound(wav_path, winsound.SND_FILENAME | winsound.SND_ASYNC)
        except Exception:
            os.startfile(wav_path)

    def _on_preview_err(self, err: str):
        can_prev = (self._current_voice_provider() == "gptsovits") or (not self.chk_ai_voice.isChecked())
        self.btn_preview.setEnabled(can_prev)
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
        for spn_name in ("spn_pct", "spn_auto_extra", "spn_parts", "spn_speed", "spn_vol"):
            spn = getattr(self, spn_name, None)
            if spn is not None:
                try:
                    spn.interpretText()
                except Exception:
                    pass
        h_idx = max(0, self.hook_grp.checkedId())
        wmode = self._current_work_mode()
        return {
            "work_mode": wmode,
            "condense_subtitle_mode": (
                str(self.cmb_condense_sub.currentData() or "original")
                if hasattr(self, "cmb_condense_sub")
                else "original"
            ),
            "ai_backend": self._current_ai_backend(),
            "agy_preferred_model": (
                str(self.cmb_agy_model.currentData() or "auto:hydrogen").strip()
                if hasattr(self, "cmb_agy_model")
                else str(self.cfg.get("agy_preferred_model") or "auto:hydrogen")
            ),
            "country_locale": self.cmb_country.currentData() or "en-US",
            "voice_provider": self._current_voice_provider(),
            "auto_voice_by_ai": False if self._current_voice_provider() == "gptsovits" else self.chk_ai_voice.isChecked(),
            "voice_id": (
                (self.cmb_voice.currentData() or "")
                if self._current_voice_provider() == "gptsovits"
                else ("" if self.chk_ai_voice.isChecked() else (self.cmb_voice.currentData() or ""))
            ),
            "hook_placement": "none" if wmode == "condense" else self._hook_values[h_idx],
            "duration_percent": int(self.spn_pct.value()),
            "auto_channel_extra_count": int(self.spn_auto_extra.value()) if hasattr(self, "spn_auto_extra") else 0,
            "split_parts": int(self.spn_parts.value()) if hasattr(self, "spn_parts") else 0,
            "final_speed": round(float(self.spn_speed.value()), 2),
            "final_volume_pct": int(self.spn_vol.value()),
            "keep_original_audio": self.chk_keep_orig_audio.isChecked() if hasattr(self, "chk_keep_orig_audio") else False,
            "original_audio_volume_pct": int(self.spn_orig_vol.value()) if hasattr(self, "spn_orig_vol") else 15,
            "frame_transform": dict(self.frame_transform),
            "pause_for_frame_edit": self.chk_pause_frame.isChecked(),
            "random_mirror": self.chk_random_mirror.isChecked() if hasattr(self, "chk_random_mirror") else False,
            "max_quality_ai": self.chk_max_quality_ai.isChecked() if hasattr(self, "chk_max_quality_ai") else False,
            "output_mode": "capcut_draft" if self.out_grp.checkedId() == 1 else "render_form",
            "skip_master_mp4": self.chk_skip_mp4.isChecked() if hasattr(self, "chk_skip_mp4") else False,
            "capcut_drafts_dir": self.edt_cc_dir.text().strip(),
            "cookie_mode": self._current_cookie_mode(),
        }

    def _enqueue_current_input(self) -> dict[str, Any] | None:
        raw_txt = self.src_input.toPlainText()
        if not raw_txt.strip():
            return None
        lines, invalid = self._parse_valid_sources(raw_txt)
        if not lines:
            sample = invalid[0][:80] if invalid else ""
            QMessageBox.warning(
                self,
                "Nguồn video không hợp lệ",
                f"Đã tự chặn {len(invalid)} dòng văn bản/log không phải link YouTube/TikTok hoặc file video có thật trên máy.\n\n"
                f"Ví dụ dòng bị chặn:\n{sample}\n\n"
                "Hãy xóa ô Nguồn Video rồi dán đúng link video hoặc chọn '+ File từ máy'.",
            )
            return None
        if invalid:
            self._append_log(
                f"🧹 [Bộ lọc Nguồn Video] Đã tự bỏ qua {len(invalid)} dòng văn bản không hợp lệ, giữ lại {len(lines)} link/file video chuẩn.",
                logging.INFO,
            )
        snap = self._collect_snapshot()
        if len(lines) >= 2:
            added = self.queue.add({
                "source": f"[Gộp {len(lines)} video] {lines[0]}",
                "sources": lines,
                "config_snapshot": snap,
            })
        else:
            added = self.queue.add({"source": lines[0], "config_snapshot": snap})
        self.src_input.clear()
        self._persist_input_links()
        self._refresh_queue_table()
        return added

    def _add_to_queue(self):
        raw_txt = self.src_input.toPlainText().strip()
        if not raw_txt:
            QMessageBox.information(self, "Thiếu link", "Hãy dán ít nhất 1 link hoặc chọn file từ máy.")
            return
        added = self._enqueue_current_input()
        if not added:
            return
        if self.worker and self.worker.isRunning():
            self.lbl_status.setText("➕ Đã thêm vào Danh sách — máy đang chạy sẽ TỰ ĐỘNG render nối tiếp bài này!")
            self._append_log(
                f"➕ [Hàng Đợi Động] Đã xếp nối tiếp: {added.get('source', '')[:72]} → tự động render ngay sau bài đang chạy!",
                logging.INFO,
            )
        else:
            self.lbl_status.setText("➕ Đã thêm vào Danh sách chờ — bấm '▶ Bắt Đầu Chạy' để render.")

    @staticmethod
    def _resolve_job_copy_data(job: dict[str, Any]) -> tuple[str, str, list[str]]:
        """Extract `(title, tiktok_caption, hashtags)` strictly from a job inside `self.queue`."""
        ttl = str(job.get("result_title") or "").strip()
        cap = str(job.get("result_caption") or "").strip()
        tags = [str(t).strip() for t in (job.get("result_hashtags") or []) if str(t).strip()]
        out_p = str(job.get("output_path") or "").strip()
        if not ttl and out_p:
            p = Path(out_p)
            cand_dir = p if p.is_dir() else p.parent
            sidecar = cand_dir / "tiktok_caption.txt"
            if sidecar.is_file():
                try:
                    raw_txt = sidecar.read_text(encoding="utf-8")
                    lines_sc = [ln.strip() for ln in raw_txt.splitlines() if ln.strip()]
                    for i, ln in enumerate(lines_sc):
                        if "COPY DÁN NGAY" in ln and i + 1 < len(lines_sc):
                            cap = cap or lines_sc[i + 1]
                        elif "CHỈ TITLE" in ln and i + 1 < len(lines_sc):
                            ttl = ttl or lines_sc[i + 1]
                except Exception:
                    pass
            if not ttl:
                ttl = p.stem.replace("？", "?") if p.suffix else p.name.replace("？", "?")
        if not tags and "#" in cap:
            tags = [w for w in cap.split() if w.startswith("#")]
        if ttl and not cap:
            cap = f"{ttl} {' '.join(tags)}".strip()
        return ttl, cap, tags

    def _update_delete_btn_label(self):
        if not hasattr(self, "btn_del_q"):
            return
        n_sel = len(getattr(self, "_checked_job_ids", set()))
        compact = bool(getattr(self, "_right_pane_compact", False))
        if n_sel > 0:
            self.btn_del_q.setText(f"Xóa ({n_sel})" if compact else f"🗑 Xóa ({n_sel})")
        else:
            self.btn_del_q.setText("Xóa" if compact else "🗑 Xóa")

    def _on_select_all_queue_toggled(self, checked: bool):
        jobs = self.queue.snapshot()
        selectable = {
            str(j.get("id"))
            for j in jobs
            if j.get("id") and str(j.get("status") or "").lower() != "running"
        }
        if checked:
            self._checked_job_ids = set(selectable)
        else:
            self._checked_job_ids.clear()
        for jid, chk_w in getattr(self, "_q_chk_refs", {}).items():
            chk_w.blockSignals(True)
            chk_w.setChecked(jid in self._checked_job_ids)
            chk_w.blockSignals(False)
        self._update_delete_btn_label()

    def _on_queue_item_checked(self, jid: str, checked: bool):
        if checked:
            self._checked_job_ids.add(str(jid))
        else:
            self._checked_job_ids.discard(str(jid))
        jobs = self.queue.snapshot()
        selectable = {
            str(j.get("id"))
            for j in jobs
            if j.get("id") and str(j.get("status") or "").lower() != "running"
        }
        if hasattr(self, "chk_q_all"):
            self.chk_q_all.blockSignals(True)
            self.chk_q_all.setChecked(bool(selectable) and selectable.issubset(self._checked_job_ids))
            self.chk_q_all.blockSignals(False)
        self._update_delete_btn_label()

    def _refresh_queue_table(self):
        jobs = self.queue.snapshot()
        valid_ids = {str(j.get("id")) for j in jobs if j.get("id")}
        self._checked_job_ids &= valid_ids
        selectable_ids = {
            str(j.get("id"))
            for j in jobs
            if j.get("id") and str(j.get("status") or "").lower() != "running"
        }
        has_jobs = len(jobs) > 0
        is_running = bool(self.worker and self.worker.isRunning())
        has_pending = any(str(j.get("status") or "") == "pending" for j in jobs)

        if hasattr(self, "lbl_queue_count"):
            self.lbl_queue_count.setText(f"{len(jobs)} mục")
        if hasattr(self, "queue_stack"):
            self.queue_stack.setCurrentIndex(1 if has_jobs else 0)
        if hasattr(self, "chk_q_all"):
            self.chk_q_all.blockSignals(True)
            self.chk_q_all.setEnabled(bool(selectable_ids))
            self.chk_q_all.setChecked(bool(selectable_ids) and selectable_ids.issubset(self._checked_job_ids))
            self.chk_q_all.blockSignals(False)
        if hasattr(self, "btn_run_q"):
            self.btn_run_q.setEnabled(has_pending and not is_running)
        if hasattr(self, "btn_retry_q"):
            self.btn_retry_q.setEnabled(has_jobs)
        if hasattr(self, "btn_del_q"):
            self.btn_del_q.setEnabled(bool(selectable_ids))
        self._update_delete_btn_label()

        # Keep hidden q_table synced
        self.q_table.setRowCount(0)
        for r, j in enumerate(jobs):
            self.q_table.insertRow(r)
            self.q_table.setItem(r, 0, QTableWidgetItem(str(j.get("status", "pending"))))
            self.q_table.setItem(r, 1, QTableWidgetItem(str((j.get("config_snapshot") or {}).get("work_mode", "review"))))
            it_hidden = QTableWidgetItem(str(j.get("source", "")))
            it_hidden.setData(Qt.ItemDataRole.UserRole, j.get("id"))
            self.q_table.setItem(r, 2, it_hidden)

        if not hasattr(self, "q_cards_lay"):
            return
        self._q_chk_refs: dict[str, QCheckBox] = {}
        self._q_copy_ttl_btns: dict[str, QPushButton] = {}
        self._q_copy_tag_btns: dict[str, QPushButton] = {}
        self._avatar_lbl_refs = {}
        missing_avatars: list[tuple[str, str]] = []

        while self.q_cards_lay.count() > 0:
            child = self.q_cards_lay.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

        st_map = {
            "done": ("✓ Đã xong", "#34D399"),
            "running": ("● Đang chạy", "#60A5FA"),
            "failed": ("✕ Bị lỗi", "#F87171"),
            "error": ("✕ Bị lỗi", "#F87171"),
            "pending": ("⏳ Đang chờ", "#94A3B8"),
        }

        for j in jobs:
            jid = str(j.get("id") or "")
            raw_st = str(j.get("status", "pending")).lower()
            snap = j.get("config_snapshot") or {}
            src_str = str(j.get("source") or "")

            extra_n = int(snap.get("auto_channel_extra_count") or 0)
            extra_tag = f" · +{extra_n} kênh" if extra_n > 0 else ""
            part_n = int(snap.get("split_parts") or 0)
            part_tag = f" · {part_n} Part" if part_n >= 2 else ""
            if snap.get("work_mode") == "condense":
                sub_tag = {"original": "SubGốc", "translate": "DịchSub", "off": "TắtSub"}.get(
                    str(snap.get("condense_subtitle_mode") or "original"), "SubGốc"
                )
                meta = f"✂️ Thu Gọn {snap.get('duration_percent', 50)}%{extra_tag}{part_tag} · {sub_tag}"
            else:
                meta = f"🎙️ Review {snap.get('country_locale', 'en-US')} · {snap.get('duration_percent', 25)}%{extra_tag}{part_tag}"

            first_src = self._resolve_job_primary_source(j)
            plat = str(j.get("channel_platform") or detect_source_platform(first_src))
            ch_name = str(j.get("channel_name") or "").strip()
            ch_av = str(j.get("channel_avatar_path") or "").strip()
            if ch_av and not os.path.isfile(ch_av):
                ch_av = ""
            if plat in ("youtube", "tiktok") and not ch_av and jid and jid not in self._avatar_fetched_ids:
                self._avatar_fetched_ids.add(jid)
                missing_avatars.append((jid, first_src))

            ch_prefix = f"{ch_name} · " if ch_name else ""
            meta = f"{ch_prefix}{meta}"

            srcs_all = [str(s).strip() for s in (j.get("sources") or []) if str(s).strip()]
            multi_hint = f"\n(+ {len(srcs_all) - 1} link gộp cùng)" if len(srcs_all) >= 2 else ""
            ch_tip = f"Kênh: {ch_name}\n" if ch_name else ""
            dbl_tip = (
                f"{ch_tip}Nhấp đúp để mở ngay Link #1:\n{first_src}{multi_hint}\n"
                "(Chuột phải để xem toàn bộ danh sách link & cấu hình)"
            )

            card = QFrame()
            card.setObjectName("QueueRowCard")
            card.setProperty("jobState", raw_st)
            card.setCursor(Qt.CursorShape.PointingHandCursor)
            card.setToolTip(dbl_tip)
            card.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            card.customContextMenuRequested.connect(
                lambda pos, j_id=jid, w=card: self._show_queue_row_menu(j_id, w.mapToGlobal(pos))
            )
            card.mouseDoubleClickEvent = lambda _ev, j_id=jid: self._open_job_original_source(j_id)

            row_lay = QHBoxLayout(card)
            row_lay.setContentsMargins(10, 7, 10, 7)
            row_lay.setSpacing(8)

            chk = QCheckBox()
            chk.setFixedWidth(20)
            chk.setEnabled(raw_st != "running")
            chk.setChecked(jid in self._checked_job_ids)
            chk.toggled.connect(lambda c, j_id=jid: self._on_queue_item_checked(j_id, c))
            row_lay.addWidget(chk, 0, Qt.AlignmentFlag.AlignVCenter)
            self._q_chk_refs[jid] = chk

            lbl_av = QLabel()
            lbl_av.setFixedSize(36, 36)
            lbl_av.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl_av.setPixmap(_make_circular_avatar_pixmap(ch_av, size=36, platform=plat, channel_name=ch_name))
            lbl_av.setToolTip(dbl_tip)
            lbl_av.mouseDoubleClickEvent = lambda _ev, j_id=jid: self._open_job_original_source(j_id)
            row_lay.addWidget(lbl_av, 0, Qt.AlignmentFlag.AlignVCenter)
            self._avatar_lbl_refs[jid] = lbl_av

            st_lbl, st_hex = st_map.get(raw_st, (raw_st, "#CBD5E1"))
            lbl_st = QLabel(st_lbl)
            lbl_st.setFixedWidth(78)
            lbl_st.setStyleSheet(f"color: {st_hex}; font-size: 11.5px; font-weight: 700;")
            lbl_st.mouseDoubleClickEvent = lambda _ev, j_id=jid: self._open_job_original_source(j_id)
            row_lay.addWidget(lbl_st, 0, Qt.AlignmentFlag.AlignVCenter)

            txt_col = QVBoxLayout()
            txt_col.setContentsMargins(0, 0, 0, 0)
            txt_col.setSpacing(2)

            ttl, cap, tags = self._resolve_job_copy_data(j) if raw_st == "done" else ("", "", [])
            if raw_st == "done" and (ttl or cap):
                lbl_main = QLabel(ttl or cap)
                lbl_main.setWordWrap(True)
                lbl_main.setStyleSheet("color: #F8FAFC; font-size: 12px; font-weight: 700;")
                lbl_main.mouseDoubleClickEvent = lambda _ev, j_id=jid: self._open_job_original_source(j_id)
                txt_col.addWidget(lbl_main)

                tags_html = f'<span style="color:#60A5FA; font-weight:600;">{html.escape(" ".join(tags))}</span>  •  ' if tags else ""
                lbl_sub = QLabel(f'{tags_html}<span style="color:#8B98AD;">{html.escape(meta)}</span>')
                lbl_sub.setTextFormat(Qt.TextFormat.RichText)
                lbl_sub.setWordWrap(True)
                lbl_sub.setStyleSheet("font-size: 11px;")
                lbl_sub.mouseDoubleClickEvent = lambda _ev, j_id=jid: self._open_job_original_source(j_id)
                txt_col.addWidget(lbl_sub)
            else:
                lbl_main = QLabel(src_str)
                lbl_main.setWordWrap(True)
                lbl_main.setToolTip(dbl_tip)
                main_col = "#FCA5A5" if raw_st in ("failed", "error") else "#E2E8F0"
                lbl_main.setStyleSheet(f"color: {main_col}; font-size: 12px; font-weight: 600;")
                lbl_main.mouseDoubleClickEvent = lambda _ev, j_id=jid: self._open_job_original_source(j_id)
                txt_col.addWidget(lbl_main)

                err_txt = str(j.get("error") or "").strip()
                sub_txt = f"Lỗi: {err_txt[:110]}" if (raw_st in ("failed", "error") and err_txt) else meta
                sub_col = "#F87171" if raw_st in ("failed", "error") else "#8B98AD"
                lbl_sub = QLabel(sub_txt)
                lbl_sub.setWordWrap(True)
                lbl_sub.setStyleSheet(f"color: {sub_col}; font-size: 11px;")
                lbl_sub.mouseDoubleClickEvent = lambda _ev, j_id=jid: self._open_job_original_source(j_id)
                txt_col.addWidget(lbl_sub)

            row_lay.addLayout(txt_col, 1)

            # Compact inline action buttons on the right
            if raw_st == "done" and (ttl or cap):
                btn_box = QHBoxLayout()
                btn_box.setContentsMargins(0, 0, 0, 0)
                btn_box.setSpacing(4)

                ttl_copied = jid in self._copied_titles_session
                b_ttl = QPushButton("✓ Title" if ttl_copied else "Copy Title")
                b_ttl.setObjectName("MiniCopiedBtn" if ttl_copied else "MiniCopyBtn")
                b_ttl.setCursor(Qt.CursorShape.PointingHandCursor)
                b_ttl.setToolTip(f"Sao chép riêng Title:\n{ttl}")
                b_ttl.clicked.connect(lambda _=False, j_id=jid: self._copy_queue_job_text(j_id, with_hashtags=False))
                btn_box.addWidget(b_ttl)
                self._q_copy_ttl_btns[jid] = b_ttl

                cap_copied = jid in self._copied_captions_session
                b_tag = QPushButton("✓ Title+#Tag" if cap_copied else "Title+#Tag")
                b_tag.setObjectName("MiniCopiedBtn" if cap_copied else "MiniCopyTagBtn")
                b_tag.setCursor(Qt.CursorShape.PointingHandCursor)
                b_tag.setToolTip(f"Sao chép Title + #Hashtag TikTok:\n{cap}")
                b_tag.clicked.connect(lambda _=False, j_id=jid: self._copy_queue_job_text(j_id, with_hashtags=True))
                btn_box.addWidget(b_tag)
                self._q_copy_tag_btns[jid] = b_tag

                row_lay.addLayout(btn_box)
            elif raw_st in ("failed", "error"):
                b_ret = QPushButton("↻ Lại")
                b_ret.setObjectName("MiniCopyBtn")
                b_ret.setCursor(Qt.CursorShape.PointingHandCursor)
                b_ret.setToolTip("Chạy lại mục bị lỗi này")
                b_ret.clicked.connect(lambda _=False, j_id=jid: self._retry_queue_jobs([j_id], auto_start=True))
                row_lay.addWidget(b_ret, 0, Qt.AlignmentFlag.AlignVCenter)

            self.q_cards_lay.addWidget(card)
        self.q_cards_lay.addStretch()
        if missing_avatars:
            self._start_avatar_batch(missing_avatars)

    def _start_avatar_batch(self, items: list[tuple[str, str]]):
        if not items:
            return
        worker = ChannelAvatarBatchWorker(items)
        worker.avatar_ready.connect(self._on_channel_avatar_ready)
        worker.finished.connect(lambda w=worker: self._cleanup_avatar_worker(w))
        self._avatar_workers.append(worker)
        worker.start()

    def _cleanup_avatar_worker(self, worker: ChannelAvatarBatchWorker):
        try:
            if worker in self._avatar_workers:
                self._avatar_workers.remove(worker)
            worker.deleteLater()
        except Exception:
            pass

    def _on_channel_avatar_ready(self, jid: str, platform: str, channel_name: str, avatar_path: str):
        if not jid or (not channel_name and not avatar_path):
            return
        try:
            self.queue.update(
                jid,
                channel_platform=platform,
                channel_name=channel_name,
                channel_avatar_path=avatar_path,
            )
        except Exception:
            pass
        lbl_av = (getattr(self, "_avatar_lbl_refs", None) or {}).get(jid)
        if lbl_av is not None:
            try:
                lbl_av.setPixmap(
                    _make_circular_avatar_pixmap(
                        avatar_path=avatar_path,
                        size=36,
                        platform=platform,
                        channel_name=channel_name,
                    )
                )
                if channel_name:
                    cur_tip = lbl_av.toolTip() or ""
                    if f"Kênh: {channel_name}" not in cur_tip:
                        lbl_av.setToolTip(f"Kênh: {channel_name}\n{cur_tip}")
            except Exception:
                pass

    def _remove_selected_queue(self):
        target_ids = set(getattr(self, "_checked_job_ids", set()))
        if not target_ids:
            self.lbl_status.setText("💡 Hãy tích ô chọn bên trái mục cần xóa (hoặc tích 'Tất cả' để xóa sạch 1 phát)!")
            return
        removed = self.queue.remove_many(target_ids, skip_running=True)
        self._checked_job_ids.clear()
        if hasattr(self, "chk_q_all"):
            self.chk_q_all.blockSignals(True)
            self.chk_q_all.setChecked(False)
            self.chk_q_all.blockSignals(False)
        self._refresh_queue_table()
        self.lbl_status.setText(f"🧹 Đã xóa {removed} mục khỏi danh sách render!")

    def _retry_queue_jobs(self, job_ids: list[str] | None = None, auto_start: bool = True):
        """Reset ticked (or all failed/stopped) queue jobs back to pending and optionally start queue."""
        target_ids: list[str] = list(job_ids or [])
        if not target_ids and getattr(self, "_checked_job_ids", None):
            target_ids = list(self._checked_job_ids)
        if not target_ids:
            for j in self.queue.snapshot():
                if str(j.get("status") or "").lower() in ("failed", "stopped", "error"):
                    target_ids.append(str(j.get("id")))
        if not target_ids:
            QMessageBox.information(self, "Không có mục cần chạy lại", "Hãy tích chọn mục muốn chạy lại (hoặc chưa có mục nào bị lỗi).")
            return
        for jid in target_ids:
            self.queue.update(jid, status="pending", error="")
        self._refresh_queue_table()
        if auto_start:
            self._ensure_worker_running()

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
        if job.get("result_caption"):
            lines.insert(0, f"🏷️ Caption TikTok đã tạo:\n{job.get('result_caption')}\n")
        if job.get("error"):
            lines.append(f"\nLỗi gần nhất:\n{job.get('error')}")
        box = QMessageBox(self)
        box.setWindowTitle("Cấu hình riêng của video")
        box.setText("\n".join(lines))
        box.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        btn_copy_cap = (
            box.addButton("📋 Copy Caption TikTok", QMessageBox.ButtonRole.ActionRole)
            if job.get("result_caption")
            else None
        )
        btn_copy = box.addButton("📋 Copy Link", QMessageBox.ButtonRole.ActionRole)
        btn_load = box.addButton("✏ Đưa lên ô nhập để chỉnh lại", QMessageBox.ButtonRole.ActionRole)
        box.addButton("Đóng", QMessageBox.ButtonRole.AcceptRole)
        box.exec()
        if btn_copy_cap and box.clickedButton() == btn_copy_cap:
            QApplication.clipboard().setText(str(job.get("result_caption") or ""))
            self.lbl_status.setText("✅ Đã copy Caption + Hashtag TikTok vào Clipboard!")
        elif box.clickedButton() == btn_copy:
            QApplication.clipboard().setText(links_txt)
            self.lbl_status.setText("📋 Đã copy link vào Clipboard!")
        elif box.clickedButton() == btn_load:
            self.src_input.setPlainText(links_txt)
            self.lbl_status.setText("✏ Đã đưa link lên ô nhập để bạn chỉnh lại cấu hình!")

    @staticmethod
    def _resolve_job_primary_source(job: dict[str, Any]) -> str:
        """Always return Link #1 (the very first source URL or local file) for single or multi-link jobs."""
        import re

        srcs = job.get("sources")
        cand = ""
        if isinstance(srcs, list) and srcs:
            cand = next((str(s).strip() for s in srcs if str(s or "").strip()), "")
        if not cand:
            raw_source = str(job.get("source") or "").strip()
            cand = next((ln.strip() for ln in raw_source.splitlines() if ln.strip()), "")
        if not cand:
            return ""
        m_url = re.search(r"https?://[^\s,;\"'<>]+", cand)
        if m_url:
            return m_url.group(0).strip()
        cand = re.sub(r"^\[Gộp\s+\d+\s+video\]\s*", "", cand).strip()
        return cand

    def _open_job_original_source(self, jid: str) -> str:
        """Open Link #1 (original YouTube/TikTok URL or local source file) on double-click."""
        import webbrowser

        job = next((j for j in self.queue.snapshot() if str(j.get("id")) == str(jid)), None)
        if not job:
            return ""
        target = self._resolve_job_primary_source(job)
        if not target:
            return ""
        srcs_cnt = len([s for s in (job.get("sources") or []) if str(s).strip()])
        prefix_lbl = f"Link #1 (trong {srcs_cnt} link)" if srcs_cnt >= 2 else "link nguồn gốc"
        if target.lower().startswith(("http://", "https://")):
            ok = QDesktopServices.openUrl(QUrl(target))
            if not ok:
                webbrowser.open(target)
            self.lbl_status.setText(f"🌐 Đã mở {prefix_lbl}: {target[:70]}")
            return target
        p = Path(target)
        if p.exists():
            os.startfile(str(p.resolve()))
            self.lbl_status.setText(f"📂 Đã mở file nguồn gốc: {p.name}")
            return str(p.resolve())
        self.lbl_status.setText(f"⚠️ Không tìm thấy nguồn gốc: {target[:68]}")
        return target

    def _show_queue_row_menu(self, jid: str, global_pos):
        from PySide6.QtWidgets import QMenu

        job = next((j for j in self.queue.snapshot() if str(j.get("id")) == str(jid)), None)
        if not job:
            return
        ttl, cap, _tags = self._resolve_job_copy_data(job) if str(job.get("status") or "") == "done" else ("", "", [])
        out_p = str(job.get("output_path") or "").strip()

        menu = QMenu(self)
        act_open_src = menu.addAction("🌐 Mở link / video nguồn gốc")
        act_ttl = menu.addAction("🎬 Copy riêng Title") if ttl else None
        act_cap = menu.addAction("📋 Copy Title + #Hashtag") if cap else None
        act_dir = menu.addAction("📂 Mở thư mục chứa video xuất") if out_p else None
        act_cfg = menu.addAction("👁 Xem cấu hình & link gốc")
        act_copy_lnk = menu.addAction("🔗 Copy Link gốc")
        act_load = menu.addAction("✏ Đưa link lên ô nhập bên trái")
        act_one = menu.addAction("🔄 Chạy lại mục này")
        act_del = menu.addAction("🗑 Xóa mục này") if str(job.get("status") or "").lower() != "running" else None

        chosen = menu.exec(global_pos)
        if chosen is None:
            return
        if chosen == act_open_src:
            self._open_job_original_source(jid)
        elif act_ttl and chosen == act_ttl:
            self._copy_queue_job_text(jid, with_hashtags=False)
        elif act_cap and chosen == act_cap:
            self._copy_queue_job_text(jid, with_hashtags=True)
        elif act_dir and chosen == act_dir and out_p:
            p = Path(out_p)
            target_dir = p if p.is_dir() else p.parent
            if target_dir.is_dir():
                os.startfile(str(target_dir))
        elif chosen == act_cfg:
            self._show_queue_job_config(jid)
        elif chosen == act_copy_lnk:
            QApplication.clipboard().setText(self._get_job_links_text(job))
            self.lbl_status.setText("📋 Đã sao chép link gốc vào Clipboard!")
        elif chosen == act_load:
            self.src_input.setPlainText(self._get_job_links_text(job))
            self.lbl_status.setText("✏ Đã đưa link lên ô nhập bên trái!")
        elif chosen == act_one:
            self._retry_queue_jobs([jid], auto_start=True)
        elif act_del and chosen == act_del:
            self._checked_job_ids.discard(jid)
            self.queue.remove(jid)
            self._refresh_queue_table()

    def _persist_input_links(self):
        if hasattr(self, "src_input"):
            self.cfg["last_input_links"] = self.src_input.toPlainText().strip()
            save_config(self.cfg)

    def _ensure_worker_running(self):
        if self.worker and self.worker.isRunning():
            return
        pending = [j for j in self.queue.snapshot() if str(j.get("status") or "") == "pending"]
        if not pending:
            return
        self._manual_stopped = False
        self._start_worker(jobs=[], queue_obj=self.queue)

    def _run_immediate(self):
        self._persist_input_links()
        raw_txt = self.src_input.toPlainText().strip()
        if raw_txt:
            added = self._enqueue_current_input()
            if not added:
                return
            if self.worker and self.worker.isRunning():
                self.lbl_status.setText("➕ Đang render bài trước — đã tự xếp bài mới chạy nối tiếp ngay sau đó!")
                self._append_log(
                    f"➕ [Hàng Đợi Động] Đã thêm: {added.get('source', '')[:72]} → sẽ tự động render nối tiếp!",
                    logging.INFO,
                )
                return
            self._ensure_worker_running()
            return

        # Empty input box: if queue has pending items, start draining them right away!
        has_pending = any(str(j.get("status") or "") == "pending" for j in self.queue.snapshot())
        if has_pending:
            if self.worker and self.worker.isRunning():
                self.lbl_status.setText("⚡ Hệ thống đang tự động xử lý danh sách chờ...")
            else:
                self._ensure_worker_running()
            return
        QMessageBox.information(self, "Thiếu link", "Hãy dán link vào ô bên trái trước khi bấm Chạy.")

    def _run_queue(self):
        has_pending = any(str(j.get("status") or "") == "pending" for j in self.queue.snapshot())
        if not has_pending:
            QMessageBox.information(self, "Không có bài chờ", "Hiện không có mục nào ở trạng thái Chờ để chạy.")
            return
        if self.worker and self.worker.isRunning():
            self.lbl_status.setText("⚡ Máy đang chạy — mọi mục Chờ sẽ tự động được render lần lượt!")
            return
        self._ensure_worker_running()

    def _start_worker(self, jobs: list[dict[str, Any]], queue_obj: JobQueue | None):
        self.log_view.clear()
        self.prog_bar.setValue(0)
        self._set_stepper_stage(0, all_done=False)
        if hasattr(self, "btn_run_now"):
            self.btn_run_now.setText("▶  Thêm Chạy Tiếp")
        if hasattr(self, "btn_stop"):
            self.btn_stop.setEnabled(True)
        self.worker = PipelineWorker(jobs, queue_obj=queue_obj)
        self.worker.log_msg.connect(self._append_log)
        self.worker.progress.connect(self._on_progress)
        self.worker.job_done.connect(self._on_job_done)
        self.worker.job_error.connect(self._on_job_error)
        self.worker.queue_finished.connect(self._on_queue_finished)
        self.worker.media_loaded.connect(self._on_worker_media_loaded)
        self.worker.request_frame_edit.connect(self._on_worker_request_frame_edit)
        self.worker.start()
        self._refresh_queue_table()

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
        self._manual_stopped = True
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
            if hasattr(self, "btn_run_now"):
                self.btn_run_now.setEnabled(True)
                self.btn_run_now.setText("▶  Bắt Đầu Chạy")
            if hasattr(self, "btn_stop"):
                self.btn_stop.setEnabled(False)
            self._set_stepper_stage(-1, all_done=False)
            self.lbl_status.setText("⏹ Đã dừng tiến trình — sẵn sàng chạy lại ngay!")
            self._append_log("⏹ Đã dừng xong — bạn có thể bấm Chạy lại ngay lập tức!", logging.WARNING)

    def _on_progress(self, pct: int, text: str):
        self.prog_bar.setValue(pct)
        self.lbl_status.setText(text)
        self._refresh_queue_table()

    def _on_job_done(self, res: dict[str, Any]):
        mp4_out = res.get("output_mp4") or "(Đã bỏ qua xuất MP4 — Chế độ Chỉ CapCut PC)"
        cap_tiktok = str(res.get("tiktok_caption") or res.get("title") or "").strip()
        if cap_tiktok:
            self._append_log(f"🏷️ CAPTION TIKTOK (COPY SẴN): {cap_tiktok}", logging.INFO)
            QApplication.clipboard().setText(cap_tiktok)
        self._append_log(f"✅ HOÀN TẤT [{res.get('country_locale')} | {res.get('voice_id')}]: {mp4_out}", logging.INFO)
        if res.get("capcut_draft_path"):
            self._append_log(f"📦 DỰ ÁN CAPCUT PC: {res['capcut_draft_path']}", logging.INFO)
        self._set_stepper_stage(-1, all_done=True)
        self._refresh_queue_table()
        self._refresh_agy_quota()

    def _populate_agy_model_combo(self, force_refresh: bool = False):
        if not hasattr(self, "cmb_agy_model"):
            return
        saved_pref = str(self.cfg.get("agy_preferred_model") or "auto:hydrogen").strip()
        opts = AntigravityProcessor.list_selectable_models(force_refresh=force_refresh)
        self.cmb_agy_model.blockSignals(True)
        self.cmb_agy_model.clear()
        sel_idx = 0
        for idx, (m_key, m_lbl) in enumerate(opts):
            self.cmb_agy_model.addItem(m_lbl, m_key)
            if m_key == saved_pref:
                sel_idx = idx
        if opts and all(k != saved_pref for k, _ in opts) and saved_pref:
            self.cmb_agy_model.addItem(f"📌 Khóa cứng: {saved_pref}", saved_pref)
            sel_idx = self.cmb_agy_model.count() - 1
        self.cmb_agy_model.setCurrentIndex(sel_idx)
        self.cmb_agy_model.blockSignals(False)
        if force_refresh:
            self.lbl_status.setText(f"✅ Đã nạp {len(opts)} tùy chọn Model từ Antigravity CLI!")
        self._refresh_active_cfg_summary()

    def _on_agy_model_changed(self):
        if not hasattr(self, "cmb_agy_model"):
            return
        chosen_m = str(self.cmb_agy_model.currentData() or "auto:hydrogen").strip()
        self.cfg = load_config()
        self.cfg["agy_preferred_model"] = chosen_m
        save_config(self.cfg)
        self._refresh_active_cfg_summary()
        if hasattr(self, "lbl_ai_preflight"):
            self._refresh_selected_ai_status(self.cfg)

    def _copy_queue_job_text(self, jid: str, with_hashtags: bool = True):
        job = next((j for j in self.queue.snapshot() if str(j.get("id")) == str(jid)), None)
        if not job:
            return
        ttl, cap, _tags = self._resolve_job_copy_data(job)
        txt = cap if with_hashtags else ttl
        if not txt:
            return
        QApplication.clipboard().setText(txt)
        if with_hashtags:
            self._copied_captions_session.add(str(jid))
            btn = getattr(self, "_q_copy_tag_btns", {}).get(str(jid))
            if btn is not None:
                btn.setText("✓ Title+#Tag")
                btn.setObjectName("MiniCopiedBtn")
                btn.style().unpolish(btn)
                btn.style().polish(btn)
                btn.update()
            kind = "Title + #Hashtag"
        else:
            self._copied_titles_session.add(str(jid))
            btn = getattr(self, "_q_copy_ttl_btns", {}).get(str(jid))
            if btn is not None:
                btn.setText("✓ Title")
                btn.setObjectName("MiniCopiedBtn")
                btn.style().unpolish(btn)
                btn.style().polish(btn)
                btn.update()
            kind = "Title"
        preview = txt[:68].rstrip() + ("…" if len(txt) > 68 else "")
        self.lbl_status.setText(f"✅ Đã sao chép {kind}: {preview}")

    def _copy_latest_tiktok_caption(self):
        done_jobs = [j for j in reversed(self.queue.snapshot()) if str(j.get("status") or "") == "done"]
        if not done_jobs:
            self.lbl_status.setText("💡 Hiện chưa có mục nào render xong trong danh sách để sao chép.")
            return
        self._copy_queue_job_text(str(done_jobs[0].get("id")), with_hashtags=True)

    def _on_job_error(self, err: str):
        self._append_log(f"❌ {err}", logging.ERROR)
        self._refresh_queue_table()

    def _on_queue_finished(self, ok_cnt: int, err_cnt: int):
        # Zero-race guard: if new pending items were added right as the worker exited, auto-continue seamlessly!
        if not getattr(self, "_manual_stopped", False):
            if any(str(j.get("status") or "") == "pending" for j in self.queue.snapshot()):
                self.worker = None
                self._ensure_worker_running()
                return
        if hasattr(self, "btn_run_now"):
            self.btn_run_now.setEnabled(True)
            self.btn_run_now.setText("▶  Bắt Đầu Chạy")
        if hasattr(self, "btn_stop"):
            self.btn_stop.setEnabled(False)
        self.lbl_status.setText(f"✅ Đã hoàn tất danh sách render: {ok_cnt} thành công, {err_cnt} lỗi.")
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

    def _refresh_agy_quota(self, manual: bool = False):
        if getattr(self, "quota_worker", None) and self.quota_worker.isRunning():
            return
        self._quota_manual_req = bool(manual)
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
            self.btn_agy_quota.setText("Xem Quota %")
        is_manual = bool(getattr(self, "_quota_manual_req", False))
        self._quota_manual_req = False
        if info.get("ok"):
            g5 = info.get("gemini_5h")
            gw = info.get("gemini_week")
            s5 = f"{g5}%" if g5 is not None else "—"
            sw = f"{gw}%" if gw is not None else "—"
            r5 = self._format_reset_info(info.get("gemini_5h_reset", ""))
            rw = self._format_reset_info(info.get("gemini_week_reset", ""))

            p5 = f"{r5} {s5}".strip()
            pw = f"{rw} {sw}".strip()
            compact = f"● Quota: {p5} · {pw}"

            color = "#34D399" if (g5 is None or g5 >= 30) else ("#FBBF24" if g5 >= 10 else "#F87171")
            self.lbl_sb_quota.setText(compact)
            self.lbl_sb_quota.setStyleSheet(f"color: {color}; font-size: 11px; font-weight: 600;")
            self.lbl_agy_quota.setText(f"⚡ Quota Gemini còn lại:  5h ({p5})  •  Tuần ({pw})")
            self.lbl_agy_quota.setStyleSheet(
                f"background:#0E121A; border:1px solid #1F2838; border-radius:6px; padding:6px 10px; color:{color}; font-size:12px; font-weight:600;"
            )
        else:
            err = str(info.get("error") or "Chưa đăng nhập")[:160]
            self.lbl_sb_quota.setText("● Quota: —")
            self.lbl_sb_quota.setStyleSheet("color: #94A3B8; font-size: 11px;")
            self.lbl_agy_quota.setText(f"⚪ Chưa lấy được Quota ({err[:90]})")
            if is_manual:
                QMessageBox.warning(self, "Antigravity CLI", f"Chưa đăng nhập hoặc lỗi:\n{err}")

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

    def _run_async(self, fn, on_done) -> None:
        w = _AsyncTaskWorker(fn, self)
        self._bg_workers.append(w)

        def _cleanup(res, err):
            try:
                self._bg_workers.remove(w)
            except ValueError:
                pass
            on_done(res, err)

        w.done.connect(_cleanup)
        # Release completed callbacks, including any credentials used for an API test.
        w.finished.connect(w.deleteLater)
        w.start()


    def _selected_api_group(self) -> list[dict[str, Any]]:
        return self._api_groups.get(self.cmb_codex_provider.currentData(), [])


    def _populate_api_pool_combo(
        self,
        entries: list[dict[str, Any]],
        selected_id: str = "",
        selected_provider: str = "",
    ) -> None:
        self._api_pool_records = entries
        groups = api_choice_groups(entries)
        self._api_groups = {group[0]["id"]: group for group in groups}
        combo = self.cmb_codex_provider
        prev = combo.blockSignals(True)
        try:
            combo.clear()
            labels = {}
            ids: dict[str, list[str]] = {}
            for rid, group in self._api_groups.items():
                row = group[0]
                label = "XingchiAPI · Tự động" if len(group) > 1 else f"{row['name']} · {row['model']}"
                labels[rid] = label
                ids.setdefault(label, []).append(rid)
                if any(member["id"] == selected_id for member in group):
                    selected_id = rid
            # A Sheet reorder must not swap the displayed numbers for equivalent keys.
            suffix = {rid: i for group in ids.values() if len(group) > 1
                      for i, rid in enumerate(sorted(group), start=1)}
            for rid, label in labels.items():
                if rid in suffix:
                    label += f" (#{suffix[rid]})"
                combo.addItem(label, rid)
                group = self._api_groups[rid]
                if len(group) > 1:
                    priority = " → ".join(dict.fromkeys(row["model"] for row in group))
                    sources = ", ".join(dict.fromkeys(row["name"] for row in group))
                    combo.setItemData(combo.count() - 1, f"{sources}\nƯu tiên {priority}", Qt.ItemDataRole.ToolTipRole)
            # Missing preferences stay missing. Avoid displaying a different API as selected.
            combo.setPlaceholderText("API đã chọn không còn trong Sheet" if selected_id else "Chưa có API")
            if selected_id:
                chosen = combo.findData(selected_id)
            else:
                chosen = next((i for i, group in enumerate(groups) if group[0]["provider"] == selected_provider),
                              0 if groups else -1)
            combo.setCurrentIndex(chosen)
        finally:
            combo.blockSignals(prev)


    def _add_api(self) -> None:
        dialog = AddApiDialog(self, *self._api_pool_target())
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.saved_entry:
            self._sync_api_pool_from_sheet(silent=True, added=dialog.saved_entry)
        dialog.deleteLater()


    def _update_api_models(self) -> None:
        group = self._selected_api_group()
        if not group:
            QMessageBox.information(self, "Cập nhật model", "Hãy chọn một API trong danh sách.")
            return
        current = group[0]
        keep_one_of = {row["model"] for row in group}
        sources = api_sources(group)
        if len(sources) > 1:
            choices = {f"{i}. {row['name']} · {row['model']}": row for i, row in enumerate(sources, 1)}
            choice, accepted = QInputDialog.getItem(
                self, "Cập nhật model", "Chọn dòng API cần sửa", list(choices), 0, False,
            )
            if not accepted:
                return
            current = choices[choice]
            # Other source rows still belong to this selection after the edit.
            keep_one_of = set()
        dialog = AddApiDialog(self, *self._api_pool_target(), current=current, keep_one_of=keep_one_of)
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            if dialog.local_models:
                cfg = load_config()
                cfg.setdefault("api_pool_records", self._api_pool_records)
                cfg.setdefault("api_pool_selected_id", group[0]["id"])
                saved = save_local_models(current, dialog.local_models, cfg)
                self._show_api_records(saved)
                self.statusBar().showMessage("Đã lưu lựa chọn model trên máy. Google Sheet giữ nguyên.")
            elif dialog.saved_entry:
                self._sync_api_pool_from_sheet(silent=True, added=dialog.saved_entry, replaced=current)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Cập nhật model", str(exc))
        finally:
            dialog.deleteLater()


    def _sync_api_pool_from_sheet(self, silent: bool = False, added: dict | None = None,
                                  replaced: dict | None = None) -> None:
        sheet_id, gid = self._api_pool_target()
        self._api_sync_seq = seq = getattr(self, "_api_sync_seq", 0) + 1
        self.statusBar().showMessage("✅ Đã lưu API. Đang tải lại danh sách…" if added else "⏳ Đang đồng bộ API Sheet…")

        def _done(entries, err):
            if seq != self._api_sync_seq:
                return
            if err and not added:
                self.statusBar().showMessage(f"⚠️ Không đồng bộ được API Sheet. {err}")
                if not silent:
                    QMessageBox.warning(self, "API Sheet", err)
                return
            # Read the user's latest choice on the GUI thread, after the slow network call.
            cfg = load_config()
            local = isinstance(entries, dict) and "local_entries" in entries
            if local:
                if not can_use_legacy_api_pool(cfg):
                    return
                entries = entries["local_entries"]
            try:
                if err:
                    entries = api_sources(self._local_api_pool_records(cfg))
                    if replaced:
                        entries = [r for r in entries if r != source_row(replaced)]
                    if not any(row["id"] == added["id"] for row in entries):
                        entries = [*entries, added]
                if local:
                    cfg = self._save_local_api_records(entries, cfg)
                else:
                    if not err:
                        cfg["api_pool_last_sync"] = datetime.now().isoformat(timespec="seconds")
                    cfg = apply_api_pool_entries(entries, cfg, replaced=replaced)
                rows = cfg["api_pool_records"]
                self._show_api_records(cfg)
            except (OSError, ValueError):
                msg = "Không lưu được danh sách API trên máy. Hãy đồng bộ lại."
                self.statusBar().showMessage("⚠️ " + msg)
                if not silent or added:
                    QMessageBox.warning(self, "API Sheet", msg)
                return
            msg = (f"Đã nhận {len(entries)} API trên máy với {len(rows)} model. "
                   "Cần cấu hình quyền truy cập để đồng bộ API Sheet riêng tư." if local else
                   f"Đã đồng bộ {len(entries)} API với {len(rows)} model.")
            if added:
                msg = "Đã lưu API lên Sheet. " + ("Chưa tải lại được toàn bộ danh sách." if err else msg)
            self.statusBar().showMessage(msg)
            if not silent:
                QMessageBox.information(self, "API Sheet", msg)

        def _job():
            try:
                return fetch_api_pool(sheet_id=sheet_id, gid=gid)
            except RuntimeError:
                cfg = load_config()
                if added or not can_use_legacy_api_pool(cfg):
                    raise
                from core.api_pool import discover_legacy_api_pool

                records = discover_legacy_api_pool(cfg)
                if not records:
                    raise RuntimeError("Không đọc được API Sheet và chưa có API trên máy. Hãy thêm API hoặc cấu hình quyền truy cập Sheet.") from None
                return {"local_entries": records}

        self._run_async(_job, _done)


    def _refresh_selected_ai_status(self, cfg: dict[str, Any], result=None) -> None:
        """Only read the current selection's cache. A GUI change never sends a prompt."""
        from review_engine.ai_preflight import cached_selection_result, is_strict_mode, resolve_primary_provider

        provider = resolve_primary_provider(cfg)
        self.cmb_codex_provider.setToolTip(self.cmb_codex_provider.currentData(Qt.ItemDataRole.ToolTipRole) or "")
        group = self._selected_api_group() if cfg.get("ai_backend") == "codex" else []
        selected = (cfg.get("agy_preferred_model") if provider == "agy" else
                    cfg.get("custom_providers") if provider.startswith("custom:") else group)
        # A background Sheet refresh should not discard an unrelated AGY test in progress.
        if (provider, selected) != getattr(self, "_probe_selection", None):
            self._probe_selection = (provider, selected)
            self._ai_probe_seq = getattr(self, "_ai_probe_seq", 0) + 1
        strict = is_strict_mode(cfg)
        if len(group) > 1:
            hint = "Chỉ dùng các model trong nhóm." if strict else "Thử hết nhóm trước khi đổi API."
        else:
            hint = "Chỉ dùng AI đã chọn." if strict else "Chỉ đổi khi AI đã chọn không khả dụng."
        if cfg.get("ai_backend") == "codex" and self.cmb_codex_provider.currentIndex() < 0:
            self.lbl_ai_preflight.setText(f"⚠️ {self.cmb_codex_provider.placeholderText()}. {hint}")
            self.lbl_ai_preflight.setToolTip("Chọn một API trong danh sách hoặc thêm API mới.")
            return
        result = result or cached_selection_result(provider, cfg)
        if result is None:
            self.lbl_ai_preflight.setText(hint)
            self.lbl_ai_preflight.setToolTip("Bấm Test để kiểm tra riêng AI đang chọn.")
            return
        state = "Đã kết nối" if result.ok else "Kết nối lỗi"
        if result.status == "warn":
            state = {"text_unavailable": "Chỉ đọc được hình", "vision_unavailable": "Chỉ đọc được chữ"}.get(
                result.error_code, "Cần kiểm tra thêm")
        if len(group) > 1 and result.ok and result.model:
            state += f" · {result.model}"
        self.lbl_ai_preflight.setText(f"{result.icon} {state} · {result.latency_ms} ms. {hint}")
        self.lbl_ai_preflight.setToolTip(result.short_detail())


    def _test_selected_ai(self) -> None:
        from review_engine.ai_preflight import probe_selection, provider_label, resolve_primary_provider

        cfg = load_config()
        if cfg.get("ai_backend") == "codex" and self.cmb_codex_provider.currentIndex() < 0:
            QMessageBox.warning(self, "Kiểm tra AI", "Hãy chọn một API đang có trong danh sách.")
            return
        provider = resolve_primary_provider(cfg)
        self._ai_probe_seq = seq = self._ai_probe_seq + 1
        self.lbl_ai_preflight.setText("⏳ Đang kiểm tra AI đã chọn…")

        def _done(result, err):
            if seq != self._ai_probe_seq:
                return
            if err or result is None:
                self.lbl_ai_preflight.setText("🔴 Không kiểm tra được AI. Hãy thử lại.")
                return
            self._refresh_selected_ai_status(cfg, result)
            self._refresh_active_cfg_summary()
            if cfg.get("ai_backend") == "codex" and len(self._selected_api_group()) > 1:
                detail = f"{result.icon} {self.cmb_codex_provider.currentText()}"
                if result.ok and result.model:
                    detail += f"\nModel: {result.model}"
                detail += f"\n\n{result.short_detail()}"
            else:
                detail = f"{provider_label(result.provider, cfg)}\n{result.icon} {result.short_detail()}"
                if result.model:
                    detail += f"\nModel: {result.model}"
            detail += f"\nThời gian: {result.latency_ms} ms"
            show = QMessageBox.information if result.ok else QMessageBox.warning
            show(self, "Kiểm tra AI", detail)

        self._run_async(lambda: probe_selection(provider, cfg), _done)


    def _remember_ai_selection(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        if hasattr(self, "lbl_ai_preflight"):
            self._refresh_selected_ai_status(cfg)
        self._refresh_active_cfg_summary()

    def _select_api_record(self, cfg: dict[str, Any]) -> None:
        group = self._selected_api_group()
        if not group:
            return
        cfg["api_pool_records"] = self._api_pool_records
        self._remember_ai_selection(apply_api_pool_entry(group[0], cfg))

    def _local_api_pool_records(self, cfg: dict[str, Any]) -> list[dict[str, Any]]:
        if "api_pool_records" in cfg:
            return list(cfg["api_pool_records"] or [])
        records = []
        for provider, prefix, label, default_url, default_model in (
            ("agentrouter", "agentrouter", "AgentRouter", "https://agentrouter.org/v1", "deepseek-v4.1-flash"),
            ("xingchi", "codex", "XingchiAPI", "https://api.xingchiapi.com/v1", "gpt-6.3-astra"),
        ):
            url = str(cfg.get(prefix + "_base_url") or default_url).strip().rstrip("/")
            model = str(cfg.get("agentrouter_model" if provider == "agentrouter" else "codex_preferred_model") or default_model)
            keys = cfg.get(prefix + "_api_keys") or []
            if isinstance(keys, str):
                keys = keys.splitlines()
            keys = list(dict.fromkeys(str(k).strip() for k in [cfg.get(prefix + "_api_key"), *keys] if k and str(k).strip()))
            for index, key in enumerate(keys):
                rid = f"local-{provider}" + (f"-{index+1}" if index else "")
                try:
                    records.append(normalize_api_pool_entry({
                        "id": rid, "name": label, "api": key, "url": url,
                        "model": model, "status": "local",
                    }))
                except ValueError:
                    continue
        return records

    def _save_local_api_records(self, entries: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
        cfg = dict(cfg)
        cfg.pop("api_pool_last_sync", None)
        selected = next((row for row in cfg.get("api_pool_records", [])
                         if row.get("id") == cfg.get("api_pool_selected_id")), None)
        if selected and not any((row["api"], row["url"]) == (selected["api"], selected["url"])
                                for row in entries):
            cfg.pop("api_pool_selected_id", None)
        return apply_api_pool_entries(entries, cfg)

    def _api_pool_target(self) -> tuple[str, str]:
        cfg = load_config()
        return (str(cfg.get("api_pool_sheet_id") or DEFAULT_API_POOL_SHEET_ID),
                str(cfg.get("api_pool_gid") or DEFAULT_API_POOL_GID))

    def _show_api_records(self, cfg: dict[str, Any]) -> None:
        self._populate_api_pool_combo(cfg["api_pool_records"], selected_id=cfg.get("api_pool_selected_id", ""))
        self._remember_ai_selection(cfg)
        self._refresh_api_pool_status()

    def _refresh_api_pool_status(self) -> None:
        synced = str(self.cfg.get("api_pool_last_sync") or "").replace("T", " ")
        count = len({row.get("source_id", row["id"]) for row in self._api_pool_records})
        text = f"{count} API · {len(self._api_pool_records)} model"
        local = bool(self._api_pool_records) and all(row.get("status") == "local" for row in self._api_pool_records)
        self.lbl_codex_status.setText(f"API trên máy · {text}" if local else
                                     f"API Sheet · {text}" + (f" · đồng bộ {synced}" if synced else " trên máy"))


    def _current_ai_backend(self) -> str:
        if hasattr(self, "ai_grp"):
            cid = self.ai_grp.checkedId()
            if cid == 1:
                return "codex"
            if cid == 2:
                pid = ""
                if hasattr(self, "cmb_custom_provider"):
                    pid = str(self.cmb_custom_provider.currentData() or "").strip()
                return f"custom:{pid}" if pid else "agy"
            return "agy"
        return str(self.cfg.get("ai_backend") or "agy").strip().lower()

    def _get_custom_providers(self) -> list[dict[str, Any]]:
        from review_engine.ai_preflight import custom_provider_list
        self.cfg = load_config()
        return [{**row, "id": row["id"].removeprefix("custom:")}
                for row in custom_provider_list(self.cfg)]

    def _save_custom_providers(self, providers: list[dict[str, Any]], active_id: str = "") -> None:
        self.cfg = load_config()
        self.cfg["custom_providers"] = [
            {k: str(p.get(k) or "") for k in ("id", "name", "base_url", "api_key", "model")}
            for p in providers
        ]
        if active_id:
            self.cfg["ai_backend"] = f"custom:{active_id}"
        save_config(self.cfg)
        self._refresh_custom_provider_combo(select_id=active_id)

    def _refresh_custom_provider_combo(self, select_id: str = "") -> None:
        if not hasattr(self, "cmb_custom_provider"):
            return
        providers = self._get_custom_providers()
        self.cmb_custom_provider.blockSignals(True)
        self.cmb_custom_provider.clear()
        for p in providers:
            label = f"{p.get('name') or p.get('id')}  ·  {p.get('model') or '?'}"
            self.cmb_custom_provider.addItem(label, p.get("id"))
        if select_id:
            idx = self.cmb_custom_provider.findData(select_id)
            if idx >= 0:
                self.cmb_custom_provider.setCurrentIndex(idx)
        self.cmb_custom_provider.blockSignals(False)
        self._update_custom_detail_label()

    def _update_custom_detail_label(self) -> None:
        if not hasattr(self, "lbl_custom_detail"):
            return
        providers = self._get_custom_providers()
        pid = str(self.cmb_custom_provider.currentData() or "").strip() if hasattr(self, "cmb_custom_provider") else ""
        cur = next((p for p in providers if p.get("id") == pid), None)
        has_any = cur is not None
        for attr in ("btn_edit_custom", "btn_test_custom", "btn_del_custom"):
            if hasattr(self, attr):
                getattr(self, attr).setEnabled(has_any)
        if cur is None:
            self.lbl_custom_detail.setText("Chưa có API tùy chỉnh — bấm «➕ Thêm API» để thêm URL + API Key + Model.")
            return
        key = str(cur.get("api_key") or "")
        key_tail = f"••••{key[-4:]}" if key else "(không có key)"
        self.lbl_custom_detail.setText(
            f"URL: {cur.get('base_url') or '—'}  ·  Model: {cur.get('model') or '—'}  ·  Key: {key_tail}"
        )

    def _on_custom_provider_changed(self, *_args):
        if not hasattr(self, "cmb_custom_provider"):
            return
        self._update_custom_detail_label()
        if not hasattr(self, "ai_grp") or self.ai_grp.checkedId() != 2:
            return
        pid = str(self.cmb_custom_provider.currentData() or "").strip()
        if not pid:
            return
        self.cfg = load_config()
        self.cfg["ai_backend"] = f"custom:{pid}"
        save_config(self.cfg)
        self._on_ai_backend_toggled(2, save_now=False)
        if hasattr(self, "lbl_ai_preflight"):
            self._refresh_selected_ai_status(self.cfg)

    def _open_custom_provider_dialog(self, existing: dict[str, Any] | None = None) -> dict[str, Any] | None:
        dlg = CustomApiDialog(self, existing)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            return dlg.values()
        return None

    def _add_custom_provider(self):
        vals = self._open_custom_provider_dialog()
        if not vals:
            return
        import uuid
        providers = self._get_custom_providers()
        pid = f"custom_{uuid.uuid4().hex[:8]}"
        host = str(vals["base_url"]).split("://", 1)[-1].split("/", 1)[0]
        name = f"{host} · {vals['model']}" if host else str(vals["model"])
        providers.append({
            "id": pid,
            "name": name,
            "base_url": vals["base_url"],
            "api_key": vals["api_key"],
            "model": vals["model"],
        })
        self._save_custom_providers(providers, active_id=pid)
        if hasattr(self, "ai_grp") and self.ai_grp.button(2) is not None:
            self.ai_grp.button(2).setChecked(True)
        self._on_ai_backend_toggled(2, save_now=False)
        if hasattr(self, "lbl_ai_preflight"):
            self._refresh_selected_ai_status(self.cfg)

    def _edit_custom_provider(self):
        providers = self._get_custom_providers()
        pid = str(self.cmb_custom_provider.currentData() or "").strip() if hasattr(self, "cmb_custom_provider") else ""
        cur = next((p for p in providers if p.get("id") == pid), None)
        if cur is None:
            QMessageBox.information(self, "Chưa có API", "Hãy bấm «➕ Thêm API» trước.")
            return
        vals = self._open_custom_provider_dialog(cur)
        if not vals:
            return
        host = str(vals["base_url"]).split("://", 1)[-1].split("/", 1)[0]
        for p in providers:
            if p.get("id") == pid:
                p["base_url"] = vals["base_url"]
                p["api_key"] = vals["api_key"]
                p["model"] = vals["model"]
                p["name"] = f"{host} · {vals['model']}" if host else str(vals["model"])
        self._save_custom_providers(providers, active_id=pid)
        if hasattr(self, "ai_grp") and self.ai_grp.button(2) is not None:
            self.ai_grp.button(2).setChecked(True)
        self._on_ai_backend_toggled(2, save_now=False)
        if hasattr(self, "lbl_ai_preflight"):
            self._refresh_selected_ai_status(self.cfg)

    def _delete_custom_provider(self):
        providers = self._get_custom_providers()
        pid = str(self.cmb_custom_provider.currentData() or "").strip() if hasattr(self, "cmb_custom_provider") else ""
        cur = next((p for p in providers if p.get("id") == pid), None)
        if cur is None:
            return
        if QMessageBox.question(
            self,
            "Xóa API tùy chỉnh",
            f"Xóa API «{cur.get('name') or pid}» khỏi danh sách?",
            QMessageBox.Yes | QMessageBox.No,
        ) != QMessageBox.Yes:
            return
        self.cfg = load_config()
        active_be = str(self.cfg.get("ai_backend") or "").strip().lower()
        was_active = active_be == f"custom:{pid}"
        remain = [p for p in providers if p.get("id") != pid]
        self.cfg["custom_providers"] = [
            {k: str(p.get(k) or "") for k in ("id", "name", "base_url", "api_key", "model")}
            for p in remain
        ]
        if was_active:
            self.cfg["ai_backend"] = f"custom:{remain[0]['id']}" if remain else "agy"
        save_config(self.cfg)
        self._refresh_custom_provider_combo(select_id=(remain[0]["id"] if remain else ""))
        if was_active:
            if remain:
                if hasattr(self, "ai_grp") and self.ai_grp.button(2) is not None:
                    self.ai_grp.button(2).setChecked(True)
                self._on_ai_backend_toggled(2, save_now=False)
                if hasattr(self, "lbl_ai_preflight"):
                    self._refresh_selected_ai_status(self.cfg)
            else:
                if hasattr(self, "ai_grp") and self.ai_grp.button(0) is not None:
                    self.ai_grp.button(0).setChecked(True)
                self._on_ai_backend_toggled(0, save_now=False)
                if hasattr(self, "lbl_ai_preflight"):
                    self._refresh_selected_ai_status(self.cfg)
        elif hasattr(self, "lbl_ai_preflight"):
            self._refresh_selected_ai_status(self.cfg)

    def _test_custom_provider(self):
        pid = str(self.cmb_custom_provider.currentData() or "").strip() if hasattr(self, "cmb_custom_provider") else ""
        if not pid:
            QMessageBox.information(self, "Chưa có API", "Hãy bấm «➕ Thêm API» để thêm URL + API Key + Model trước.")
            return
        if hasattr(self, "lbl_custom_status"):
            self.lbl_custom_status.setText("⏳ Đang kiểm tra API tùy chỉnh thật...")
            self.lbl_custom_status.setStyleSheet("color: #fbbf24; font-size: 12px; font-weight: 600;")
        self._run_ai_preflight_async(force=False, show_popup=True, only_provider=f"custom:{pid}")

    def _on_ai_backend_toggled(self, btn_id: int, save_now: bool = True):
        if hasattr(self, "ai_grp") and self.ai_grp.button(btn_id) is not None:
            self.ai_grp.button(btn_id).setChecked(True)
        is_codex = (btn_id == 1)
        is_custom = (btn_id == 2)
        if is_custom and save_now:
            if not self._get_custom_providers():
                self._add_custom_provider()
                if not self._get_custom_providers():
                    prev_be = str(load_config().get("ai_backend") or "agy").strip().lower()
                    restore_id = 1 if prev_be == "codex" else 0
                    if hasattr(self, "ai_grp") and self.ai_grp.button(restore_id) is not None:
                        self.ai_grp.button(restore_id).setChecked(True)
                    self._on_ai_backend_toggled(restore_id, save_now=False)
                return
        self.agy_panel.setVisible(not is_codex and not is_custom)
        self.codex_panel.setVisible(is_codex)
        if hasattr(self, "custom_panel"):
            self.custom_panel.setVisible(is_custom)
        if hasattr(self, "claude_panel"):
            self.claude_panel.setVisible(False)
        if save_now:
            self.cfg = load_config()
            if is_codex:
                self.cfg["ai_backend"] = "codex"
            elif is_custom:
                pid = str(self.cmb_custom_provider.currentData() or "").strip() if hasattr(self, "cmb_custom_provider") else ""
                self.cfg["ai_backend"] = f"custom:{pid}" if pid else "agy"
            else:
                self.cfg["ai_backend"] = "agy"
            save_config(self.cfg)
            if is_codex and self._selected_api_group():
                self._select_api_record(self.cfg)
        if is_codex:
            ai_label = self.cmb_codex_provider.currentText() or "Chưa chọn API"
            self.lbl_sb_agy.setText(f"● AI: {ai_label}")
            self.lbl_sb_agy.setStyleSheet("color: #38BDF8; font-size: 11.5px; font-weight: 600;")
            self.lbl_sb_quota.setText("● API / Model đang chọn")
            self.lbl_sb_quota.setStyleSheet("color: #93C5FD; font-size: 11px; font-weight: 600;")
        elif is_custom:
            providers = self._get_custom_providers()
            pid = str(self.cmb_custom_provider.currentData() or "").strip() if hasattr(self, "cmb_custom_provider") else ""
            cur = next((p for p in providers if p.get("id") == pid), None)
            cust_lbl = str(cur.get("name") or "chưa thêm API") if cur else "chưa thêm API"
            self.lbl_sb_agy.setText(f"● AI: {cust_lbl}")
            self.lbl_sb_agy.setStyleSheet("color: #F472B6; font-size: 11.5px; font-weight: 600;")
            self.lbl_sb_quota.setText("● Quota: API tùy chỉnh")
            self.lbl_sb_quota.setStyleSheet("color: #F9A8D4; font-size: 11px; font-weight: 600;")
            if hasattr(self, "lbl_custom_status") and cur is None:
                self.lbl_custom_status.setText(
                    "Chưa có API tùy chỉnh — bấm «➕ Thêm API» để thêm URL + API Key + Model."
                )
        else:
            sel_agy = (
                str(self.cmb_agy_model.currentData() or "").strip()
                if hasattr(self, "cmb_agy_model")
                else str(self.cfg.get("agy_preferred_model") or "auto:hydrogen")
            )
            ai_lbl = AntigravityProcessor.describe_selected_model(sel_agy)
            self.lbl_sb_agy.setText(f"● AI: {ai_lbl}")
            self.lbl_sb_agy.setStyleSheet("color: #34D399; font-size: 11.5px; font-weight: 600;")
            self.lbl_sb_quota.setText("● Quota: đang kiểm tra...")
            self.lbl_sb_quota.setStyleSheet("color: #94A3B8; font-size: 11px;")
            if save_now and AntigravityProcessor.executable():
                self._refresh_agy_quota(manual=False)
        if is_custom:
            self._update_custom_detail_label()
        self._refresh_active_cfg_summary()
        if save_now and hasattr(self, "lbl_ai_preflight"):
            self._refresh_selected_ai_status(self.cfg)

    def _on_ai_strict_toggled(self, checked: bool):
        self.cfg = load_config()
        self.cfg["ai_fallback_mode"] = "strict" if checked else "auto"
        self.cfg.pop("ai_strict_mode", None)
        save_config(self.cfg)
        self._refresh_selected_ai_status(self.cfg)
        if checked:
            self.statusBar().showMessage("🔒 Chỉ dùng AI hoặc nhóm model đã chọn.")
        else:
            self.statusBar().showMessage("🛟 Dùng API dự phòng khi AI đã chọn không khả dụng.")

    def _test_agy_connection(self):
        # Kiểm tra THẬT (login + gọi prompt nhỏ + quota) thay vì chỉ kiểm tra file agy.exe tồn tại.
        self._run_ai_preflight_async(force=False, show_popup=True, only_provider="agy")

    def _test_codex_provider(self):
        self._test_selected_ai()

    def _run_ai_preflight_async(self, force: bool = False, show_popup: bool = False, only_provider: str = ""):
        """Kiểm tra AI thật ở nền (không treo UI). only_provider rỗng = probe tất cả AI đã cấu hình."""
        seq = int(getattr(self, "_ai_probe_seq", 0)) + 1
        self._ai_probe_seq = seq
        if hasattr(self, "lbl_ai_preflight"):
            self.lbl_ai_preflight.setText("⏳ Đang kiểm tra AI thật...")
        if only_provider == "agy" and hasattr(self, "lbl_agy_status"):
            self.lbl_agy_status.setText("⏳ Đang kiểm tra AGY thật (login + prompt + quota)...")
            self.lbl_agy_status.setStyleSheet("color: #fbbf24; font-size: 12px; font-weight: 600;")
        if str(only_provider).startswith("custom:") and hasattr(self, "lbl_custom_status"):
            self.lbl_custom_status.setText("⏳ Đang kiểm tra API tùy chỉnh thật (text + ảnh)...")
            self.lbl_custom_status.setStyleSheet("color: #fbbf24; font-size: 12px; font-weight: 600;")
        self.statusBar().showMessage("⏳ Đang kiểm tra kết nối AI thật (AGY / AgentRouter / XingchiAPI / API tùy chỉnh)...")
        w = AiPreflightWorker(force=force, only_provider=only_provider)
        w.finished_preflight.connect(
            lambda res, ses, single, s=seq, sp=show_popup: self._on_ai_preflight_finished(s, res, ses, single, sp)
        )
        w.failed_preflight.connect(lambda err, s=seq, sp=show_popup: self._on_ai_preflight_failed(s, err, sp))
        refs = [x for x in getattr(self, "_ai_preflight_workers", []) if x is not w and x.isRunning()]
        refs.append(w)
        self._ai_preflight_workers = refs
        self.ai_preflight_worker = w
        w.start()

    def _on_ai_preflight_finished(self, seq: int, results: dict, session: Any, single: Any, show_popup: bool = False):
        if seq != getattr(self, "_ai_probe_seq", 0):
            return
        from review_engine.ai_preflight import provider_label

        self._update_ai_preflight_labels(results if isinstance(results, dict) else {})
        if single is not None:
            ok = bool(single.ok)
            p = str(getattr(single, "provider", "") or "").strip().lower()
            detail = f"{provider_label(p or single.provider)}: {single.icon} {single.short_detail()}"
            if single.model:
                detail += f"\nModel: {single.model}"
            detail += f"\nThời gian: {single.latency_ms} ms"
            color = "#34d399" if (ok and single.status == "ok") else ("#fbbf24" if ok else "#f87171")
            if p == "agy" and hasattr(self, "lbl_agy_status"):
                self.lbl_agy_status.setText(f"{'🟢' if ok else '🔴'} AGY: {single.short_detail()}"[:190])
                self.lbl_agy_status.setToolTip(detail)
                self.lbl_agy_status.setStyleSheet(f"color: {color}; font-size: 12px; font-weight: 600;")
            elif p in ("agentrouter", "xingchi") and hasattr(self, "lbl_codex_status"):
                self.lbl_codex_status.setText(f"{'🟢' if ok else '🔴'} {p}: {single.short_detail()}"[:190])
                self.lbl_codex_status.setToolTip(detail)
                self.lbl_codex_status.setStyleSheet(f"color: {color}; font-size: 12px; font-weight: 600;")
            elif p.startswith("custom:") and hasattr(self, "lbl_custom_status"):
                self.lbl_custom_status.setText(f"{single.icon} {provider_label(p)}: {single.short_detail()}"[:240])
                self.lbl_custom_status.setToolTip(detail)
                self.lbl_custom_status.setStyleSheet(f"color: {color}; font-size: 12px; font-weight: 600;")
            self.statusBar().showMessage((("✅ " if ok else "⚠️ ") + detail.replace("\n", " · "))[:180])
            if show_popup:
                if ok:
                    QMessageBox.information(self, "Kết nối AI OK", "✅ " + detail)
                else:
                    QMessageBox.warning(self, "Kết nối AI", "⚠️ " + detail)
            return
        if session is not None:
            lines = session.summary_lines()
            if hasattr(self, "lbl_ai_preflight"):
                self.lbl_ai_preflight.setToolTip("\n".join(lines))
            if session.ok:
                msg = (
                    f"AI sẵn sàng: TEXT={provider_label(session.text_provider)} · "
                    f"VISION={provider_label(session.vision_provider)}"
                )
                self.statusBar().showMessage(("✅ " + msg)[:180])
                if show_popup:
                    QMessageBox.information(self, "Kiểm tra AI", "\n".join(lines)[:3200])
            else:
                self.statusBar().showMessage(("⚠️ " + (session.error or "Không có AI khả dụng"))[:180])
                if show_popup:
                    QMessageBox.warning(self, "Kiểm tra AI", "\n".join(lines)[:3200])

    def _on_ai_preflight_failed(self, seq: int, err: str, show_popup: bool = False):
        if seq != getattr(self, "_ai_probe_seq", 0):
            return
        msg = f"⚠️ Lỗi kiểm tra AI: {err or 'không rõ'}"
        self.statusBar().showMessage(msg)
        if hasattr(self, "lbl_ai_preflight"):
            self.lbl_ai_preflight.setText("🔴 Kiểm tra AI lỗi — bấm Test để thử lại.")
        if show_popup:
            QMessageBox.warning(self, "Kiểm tra AI", msg)

    def _update_ai_preflight_labels(self, results: dict):
        from review_engine.ai_preflight import format_status_line, provider_label

        if not results:
            return
        if hasattr(self, "lbl_ai_preflight"):
            self.lbl_ai_preflight.setText(format_status_line(results))
            tips: list[str] = []
            for p, r in results.items():
                if r is not None:
                    tips.append(f"{provider_label(p)}: {r.icon} {r.short_detail()} ({r.latency_ms} ms)")
            self.lbl_ai_preflight.setToolTip("\n".join(tips) or "Chưa có kết quả kiểm tra AI.")
        r_agy = results.get("agy")
        if r_agy is not None and hasattr(self, "lbl_agy_status"):
            self.lbl_agy_status.setText(f"{r_agy.icon} AGY: {r_agy.short_detail()}"[:190])
            self.lbl_agy_status.setToolTip(f"{provider_label('agy')}: {r_agy.icon} {r_agy.short_detail()}")
            color = "#34d399" if (r_agy.ok and r_agy.status == "ok") else ("#fbbf24" if r_agy.ok else "#f87171")
            self.lbl_agy_status.setStyleSheet(f"color: {color}; font-size: 12px; font-weight: 600;")
        codex_provider = str(self.cfg.get("codex_provider") or "xingchi").strip().lower()
        r_codex = results.get("agentrouter" if codex_provider == "agentrouter" else "xingchi")
        if r_codex is not None and hasattr(self, "lbl_codex_status"):
            codex_lbl = "AgentRouter" if codex_provider == "agentrouter" else "XingchiAPI"
            self.lbl_codex_status.setText(f"{r_codex.icon} {codex_lbl}: {r_codex.short_detail()}"[:190])
            self.lbl_codex_status.setToolTip(f"{provider_label(r_codex.provider)}: {r_codex.icon} {r_codex.short_detail()}")
            color = "#34d399" if (r_codex.ok and r_codex.status == "ok") else ("#fbbf24" if r_codex.ok else "#f87171")
            self.lbl_codex_status.setStyleSheet(f"color: {color}; font-size: 12px; font-weight: 600;")
        active_be = str(self.cfg.get("ai_backend") or "").strip().lower()
        if active_be.startswith("custom:") and hasattr(self, "lbl_custom_status"):
            r_cust = results.get(active_be)
            if r_cust is not None:
                self.lbl_custom_status.setText(f"{r_cust.icon} {provider_label(active_be)}: {r_cust.short_detail()}"[:240])
                self.lbl_custom_status.setToolTip(
                    f"{provider_label(active_be)}: {r_cust.icon} {r_cust.short_detail()} ({r_cust.latency_ms} ms)"
                )
                color = "#34d399" if (r_cust.ok and r_cust.status == "ok") else ("#fbbf24" if r_cust.ok else "#f87171")
                self.lbl_custom_status.setStyleSheet(f"color: {color}; font-size: 12px; font-weight: 600;")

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
        self._test_codex_provider()

    def _run_cloud_sync(self, mode: str = "pull", silent: bool = False, force_cookie: bool = False):
        if self.sync_worker and self.sync_worker.isRunning():
            return True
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
            return False
        if hasattr(self, "lbl_sync_status"):
            self.lbl_sync_status.setText("⏳ Đang đồng bộ với Google Sheet...")
        self.sync_worker = CloudSyncWorker(mode=mode, url=url, secret=secret, owner=owner, force_cookie=force_cookie)
        self.sync_worker.finished_sync.connect(lambda res, s=silent, m=mode: self._on_cloud_sync_done(res, s, m))
        self.sync_worker.start()
        return True

    def _on_cloud_sync_done(self, res: dict[str, Any], silent: bool, mode: str):
        self.cfg = load_config()
        recover_local = mode == "pull" and can_use_legacy_api_pool(self.cfg)
        deferred = mode == "pull" and getattr(self, "_api_bootstrap_after_cloud", False)
        if recover_local:
            entries = legacy_api_pool_entries(self.cfg)
            if entries:
                self._show_api_records(self._save_local_api_records(entries, self.cfg))
        if recover_local or deferred:
            self._api_bootstrap_after_cloud = False
            self._sync_api_pool_from_sheet(silent=True)
        if res.get("skipped"):
            return
        if res.get("ok"):
            if mode == "pull":
                ck_cnt = int(res.get("cookies_count") or 0)
                owner_applied = str(res.get("cookie_owner_applied") or "")
                txt = f"🟢 Cloud OK · {ck_cnt} Cookie sống" + (
                    f" (đã nạp cookie của {owner_applied})" if owner_applied else ""
                )
                if hasattr(self, "lbl_codex_status"):
                    self._refresh_api_pool_status()
                self._refresh_cookie_status_label()
            else:
                txt = f"🟢 {res.get('message') or 'Đồng bộ thành công!'}"
                self._refresh_cookie_status_label()
            if hasattr(self, "lbl_ai_preflight"):
                self._refresh_selected_ai_status(self.cfg)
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
        if hasattr(self, "ar_box"):
            self.ar_box.setVisible(False)
        self._select_api_record(load_config())

    @staticmethod
    def _mask_api_key(k: str) -> str:
        s = str(k or "").strip()
        if len(s) <= 12:
            return "•" * len(s)
        return f"{s[:6]}{'•' * 20}{s[-4:]}"

    def _render_ar_keys_box(self):
        if not hasattr(self, "edt_ar_keys"):
            return
        if getattr(self, "_ar_keys_revealed", False):
            self.edt_ar_keys.setReadOnly(False)
            self.edt_ar_keys.setPlainText("\n".join(getattr(self, "_ar_keys_raw", [])))
        else:
            self.edt_ar_keys.setReadOnly(True)
            masked = [self._mask_api_key(k) for k in getattr(self, "_ar_keys_raw", []) if str(k).strip()]
            self.edt_ar_keys.setPlainText("\n".join(masked))

    def _on_toggle_ar_keys_visibility(self, show_raw: bool):
        if not show_raw and getattr(self, "_ar_keys_revealed", False):
            # Capture any edits before re-masking
            edited = [ln.strip() for ln in self.edt_ar_keys.toPlainText().splitlines() if ln.strip() and "•" not in ln]
            if edited or not self.edt_ar_keys.toPlainText().strip():
                self._ar_keys_raw = edited
        self._ar_keys_revealed = bool(show_raw)
        if hasattr(self, "btn_toggle_ar_keys"):
            self.btn_toggle_ar_keys.setText("Ẩn key" if show_raw else "Hiện / Sửa key")
        self._render_ar_keys_box()

    def _save_agentrouter_settings(self):
        raw_lines = [ln.strip() for ln in self.edt_ar_keys.toPlainText().splitlines() if ln.strip()]
        if getattr(self, "_ar_keys_revealed", True) or any("•" not in ln for ln in raw_lines):
            keys = [ln for ln in raw_lines if "•" not in ln]
            self._ar_keys_raw = keys
        else:
            keys = list(getattr(self, "_ar_keys_raw", []))
        self.cfg = load_config()
        self.cfg["codex_provider"] = "agentrouter"
        self.cfg["agentrouter_base_url"] = self.edt_ar_url.text().strip() or "https://agentrouter.org/v1"
        self.cfg["agentrouter_model"] = self.edt_ar_model.text().strip() or "deepseek-v4.1-flash"
        self.cfg["agentrouter_api_keys"] = keys
        self.cfg["agentrouter_api_key"] = keys[0] if keys else ""
        save_config(self.cfg)
        self._render_ar_keys_box()
        self._refresh_active_cfg_summary()
        if hasattr(self, "lbl_ai_preflight"):
            self._refresh_selected_ai_status(self.cfg)
        QMessageBox.information(
            self,
            "Đã lưu AgentRouter",
            f"✅ Đã lưu {len(keys)} key AgentRouter ({self.cfg['agentrouter_model']}) — tự động xoay vòng khi hết/lỗi!",
        )

    def _save_settings(self):
        self.cfg = load_config()
        ck_exists = (DATA_DIR / "youtube_cookies.txt").is_file()
        self.cfg["ai_backend"] = self._current_ai_backend()
        if hasattr(self, "cmb_agy_model"):
            self.cfg["agy_preferred_model"] = str(self.cmb_agy_model.currentData() or "auto:hydrogen").strip()
        if hasattr(self, "edt_sync_owner"):
            self.cfg["cloud_owner_name"] = self.edt_sync_owner.text().strip()
        self.cfg["cookie_mode"] = "firefox" if ck_exists else "off"
        self.cfg["use_firefox_cookies"] = ck_exists
        self.cfg["youtube_cookie_file"] = str(DATA_DIR / "youtube_cookies.txt") if ck_exists else ""
        self.cfg["capcut_drafts_dir"] = self.edt_cc_dir.text().strip()
        save_config(self.cfg)
        self._refresh_active_cfg_summary()
        if hasattr(self, "lbl_ai_preflight"):
            self._refresh_selected_ai_status(self.cfg)
        QMessageBox.information(self, "Đã lưu", "✅ Đã lưu cài đặt.")


def main() -> int:
    if os.name == "nt":
        try:
            import ctypes
            _ensure_windows_shell_shortcuts()
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
        except Exception:
            pass
    app = QApplication(sys.argv)
    studio_icon = _load_studio_qicon()
    if not studio_icon.isNull():
        app.setWindowIcon(studio_icon)
    win = ReviewVideoApp()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
