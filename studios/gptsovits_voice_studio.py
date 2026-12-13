"""GPT-SoVITS Voice Studio Dialog (PySide6) — Quick Add (Drive/ZIP) + 1-Click Auto-Train.

Designed for zero-friction workflow:
- Top bar: pick local `GPT-SoVITS` folder ONCE + 1-click Start/Stop local GPU server.
- Tab 1 (Kho Giọng & Thêm Nhanh): paste 1 Google Drive `.zip` link OR pick 1 `.zip` file → auto-detects
  `.ckpt`/`.pth`/`ref.wav` and auto-transcribes `prompt_text` via Faster-Whisper (no manual typing!).
- Tab 2 (Train Giọng Mới 1-Click): pick 1 audio/video file OR paste 1 YouTube link + enter a voice name
  → click 1 button → auto-slices, auto-transcribes, trains SoVITS + GPT on RTX GPU, installs into
  ReviewVideo Pro, and exports `<name>.zip` ready for Google Drive.
"""

from __future__ import annotations

import os
import webbrowser
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.gptsovits_trainer import (
    is_valid_gptsovits_dir,
    start_local_gptsovits_server,
    stop_local_gptsovits_server,
    train_gptsovits_voice_one_click,
)
from core.gptsovits_voices import (
    DEFAULT_GPTSOVITS_URL,
    VOICES_ROOT,
    delete_gptsovits_voice_pack,
    ensure_voice_pack_ready,
    list_gptsovits_voices,
    normalize_gptsovits_url,
    save_gptsovits_voice_pack,
    test_gptsovits_connection,
)

GPTSOVITS_RELEASE_URL = "https://github.com/RVC-Boss/GPT-SoVITS/releases"


class _DriveSyncWorker(QThread):
    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(self, voice_id: str):
        super().__init__()
        self.voice_id = voice_id

    def run(self):
        try:
            pack = ensure_voice_pack_ready(self.voice_id)
            self.finished_ok.emit(pack)
        except Exception as exc:
            self.failed.emit(str(exc))


class _StartServerWorker(QThread):
    finished_res = Signal(bool, str)

    def __init__(self, gptsovits_dir: str, api_url: str):
        super().__init__()
        self.gptsovits_dir = gptsovits_dir
        self.api_url = api_url

    def run(self):
        ok, msg = start_local_gptsovits_server(self.gptsovits_dir, api_url=self.api_url, wait_sec=30.0)
        self.finished_res.emit(ok, msg)


class _TrainVoiceWorker(QThread):
    progress = Signal(int, str)
    log_line = Signal(str)
    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(self, voice_name: str, source_input: str, gptsovits_dir: str, language: str):
        super().__init__()
        self.voice_name = voice_name
        self.source_input = source_input
        self.gptsovits_dir = gptsovits_dir
        self.language = language

    def run(self):
        try:
            res = train_gptsovits_voice_one_click(
                voice_name=self.voice_name,
                source_input=self.source_input,
                gptsovits_dir=self.gptsovits_dir,
                language=self.language,
                progress_cb=lambda pct, msg: self.progress.emit(pct, msg),
                log_cb=lambda msg: self.log_line.emit(msg),
            )
            self.finished_ok.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))


class GPTSoVITSVoiceStudioDialog(QDialog):
    """2-Tab GPT-SoVITS Studio: Quick Add (Drive/ZIP) + 1-Click Voice Training."""

    def __init__(self, api_url: str = DEFAULT_GPTSOVITS_URL, gptsovits_dir: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle("🧬 Studio Giọng Tự Train (GPT-SoVITS — 1-Click Train & Drive)")
        self.resize(780, 620)
        self._api_url = normalize_gptsovits_url(api_url)
        self._gptsovits_dir = (gptsovits_dir or "").strip()
        self._sync_worker: _DriveSyncWorker | None = None
        self._srv_worker: _StartServerWorker | None = None
        self._train_worker: _TrainVoiceWorker | None = None
        self._build_ui()
        self._reload_list()

    def get_api_url(self) -> str:
        return normalize_gptsovits_url(self.edt_api_url.text())

    def get_gptsovits_dir(self) -> str:
        return self.edt_gsv_dir.text().strip()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setSpacing(10)
        root.setContentsMargins(16, 14, 16, 14)

        # Compact Top Setup Bar (GPT-SoVITS folder + 1-click Start Server)
        top_box = QGroupBox("Cài Đặt Chung (chỉ chọn 1 lần duy nhất trên máy có GPU)")
        top_lay = QVBoxLayout(top_box)
        top_lay.setSpacing(6)

        dir_row = QHBoxLayout()
        self.edt_gsv_dir = QLineEdit(self._gptsovits_dir)
        self.edt_gsv_dir.setPlaceholderText(r"Thư mục giải nén GPT-SoVITS (vd: E:\GPT-SoVITS) — để trống nếu máy phụ chỉ gọi qua mạng")
        btn_pick_gsv = QPushButton("📁 Chọn thư mục")
        btn_pick_gsv.clicked.connect(self._pick_gsv_dir)
        btn_dl_gsv = QPushButton("📥 Tải GPT-SoVITS")
        btn_dl_gsv.setToolTip("Mở trang tải gói GPT-SoVITS Windows đóng gói sẵn")
        btn_dl_gsv.clicked.connect(lambda: webbrowser.open(GPTSOVITS_RELEASE_URL))
        dir_row.addWidget(self.edt_gsv_dir, 1)
        dir_row.addWidget(btn_pick_gsv)
        dir_row.addWidget(btn_dl_gsv)
        top_lay.addLayout(dir_row)

        srv_row = QHBoxLayout()
        self.edt_api_url = QLineEdit(self._api_url)
        self.edt_api_url.setPlaceholderText("http://127.0.0.1:9880 (hoặc http://<IP-máy-chính>:9880)")
        self.btn_start_srv = QPushButton("🚀 Bật Server Giọng")
        self.btn_start_srv.clicked.connect(self._on_start_server)
        self.btn_stop_srv = QPushButton("⏹ Tắt")
        self.btn_stop_srv.setFixedWidth(68)
        self.btn_stop_srv.clicked.connect(self._on_stop_server)
        self.btn_test_srv = QPushButton("🔌 Test")
        self.btn_test_srv.setFixedWidth(72)
        self.btn_test_srv.clicked.connect(self._on_test_server)
        srv_row.addWidget(QLabel("Server URL:"))
        srv_row.addWidget(self.edt_api_url, 1)
        srv_row.addWidget(self.btn_start_srv)
        srv_row.addWidget(self.btn_stop_srv)
        srv_row.addWidget(self.btn_test_srv)
        top_lay.addLayout(srv_row)
        root.addWidget(top_box)

        # 2-Tab Main Area
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)

        # === TAB 1: Kho Giọng & Thêm Nhanh ===
        tab1 = QWidget()
        t1_lay = QVBoxLayout(tab1)
        t1_lay.setSpacing(10)

        quick_box = QGroupBox("➕ Thêm Giọng Nhanh (chỉ cần 1 Link Google Drive .zip HOẶC chọn 1 file .zip)")
        q_form = QFormLayout(quick_box)
        q_form.setSpacing(8)

        src_row = QHBoxLayout()
        self.edt_quick_src = QLineEdit()
        self.edt_quick_src.setPlaceholderText("Dán Link Google Drive (.zip) hoặc bấm chọn file .zip đã train...")
        btn_pick_zip = QPushButton("📦 Chọn file .zip")
        btn_pick_zip.clicked.connect(self._pick_quick_zip)
        src_row.addWidget(self.edt_quick_src, 1)
        src_row.addWidget(btn_pick_zip)
        q_form.addRow("Gói giọng (.zip / Drive):", src_row)

        name_lang_row = QHBoxLayout()
        self.edt_quick_name = QLineEdit()
        self.edt_quick_name.setPlaceholderText("Tên giọng (có thể để trống, tool tự lấy tên file)")
        self.cmb_quick_lang = QComboBox()
        self.cmb_quick_lang.addItem("English (en)", "en")
        self.cmb_quick_lang.addItem("Chinese (zh)", "zh")
        self.cmb_quick_lang.addItem("Japanese (ja)", "ja")
        self.cmb_quick_lang.addItem("Korean (ko)", "ko")
        self.cmb_quick_lang.setFixedWidth(130)
        self.btn_quick_add = QPushButton("➕ Thêm Giọng Ngay")
        self.btn_quick_add.setFixedWidth(150)
        self.btn_quick_add.clicked.connect(self._on_quick_add)
        name_lang_row.addWidget(self.edt_quick_name, 1)
        name_lang_row.addWidget(self.cmb_quick_lang)
        name_lang_row.addWidget(self.btn_quick_add)
        q_form.addRow("Tên & Ngôn ngữ:", name_lang_row)

        lbl_q_hint = QLabel("✨ Tool tự đọc câu mẫu (prompt_text) bằng Whisper & tự nhận file .ckpt / .pth / ref.wav — không cần điền tay!")
        lbl_q_hint.setStyleSheet("color: #94A3B8; font-size: 11px;")
        q_form.addRow("", lbl_q_hint)
        t1_lay.addWidget(quick_box)

        list_box = QGroupBox("Kho Giọng Đã Lưu Trên Máy")
        l_lay = QVBoxLayout(list_box)
        self.lst_voices = QListWidget()
        l_lay.addWidget(self.lst_voices, 1)

        act_row = QHBoxLayout()
        self.btn_sync_drive = QPushButton("☁️ Tải từ Drive về máy")
        self.btn_sync_drive.clicked.connect(self._on_sync_selected)
        btn_open_dir = QPushButton("📂 Mở thư mục kho giọng (.zip)")
        btn_open_dir.clicked.connect(self._open_voices_folder)
        self.btn_del_voice = QPushButton("🗑️ Xóa giọng")
        self.btn_del_voice.clicked.connect(self._on_delete_selected)
        act_row.addWidget(self.btn_sync_drive)
        act_row.addWidget(btn_open_dir)
        act_row.addStretch()
        act_row.addWidget(self.btn_del_voice)
        l_lay.addLayout(act_row)
        t1_lay.addWidget(list_box, 1)

        self.tabs.addTab(tab1, "🎙️ Kho Giọng & Thêm Nhanh")

        # === TAB 2: Train Giọng Mới 1-Click ===
        tab2 = QWidget()
        t2_lay = QVBoxLayout(tab2)
        t2_lay.setSpacing(10)

        tr_box = QGroupBox("🔥 Train Giọng Tự Động Từ 1 File Âm Thanh / Video Hoặc 1 Link YouTube")
        tr_form = QFormLayout(tr_box)
        tr_form.setSpacing(8)

        tn_row = QHBoxLayout()
        self.edt_train_name = QLineEdit()
        self.edt_train_name.setPlaceholderText("Ví dụ: Review_Nam_Anh_01")
        self.cmb_train_lang = QComboBox()
        self.cmb_train_lang.addItem("English (en)", "en")
        self.cmb_train_lang.addItem("Chinese (zh)", "zh")
        self.cmb_train_lang.addItem("Japanese (ja)", "ja")
        self.cmb_train_lang.addItem("Korean (ko)", "ko")
        self.cmb_train_lang.setFixedWidth(130)
        tn_row.addWidget(self.edt_train_name, 1)
        tn_row.addWidget(self.cmb_train_lang)
        tr_form.addRow("Tên giọng mới:", tn_row)

        ts_row = QHBoxLayout()
        self.edt_train_src = QLineEdit()
        self.edt_train_src.setPlaceholderText("Chọn file .mp3 / .wav / .mp4 (3–10 phút giọng sạch) HOẶC dán 1 link YouTube...")
        btn_pick_media = QPushButton("🎵 Chọn file mẫu")
        btn_pick_media.clicked.connect(self._pick_train_media)
        ts_row.addWidget(self.edt_train_src, 1)
        ts_row.addWidget(btn_pick_media)
        tr_form.addRow("Nguồn giọng mẫu:", ts_row)

        lbl_tr_hint = QLabel(
            "💡 Nên dùng đoạn giọng 3–10 phút ít nhạc nền, 1 người nói rõ ràng. "
            "Tool tự cắt câu → tự Whisper nhận diện chữ → tự train SoVITS + GPT trên RTX 3060 (~12–18 phút) → tự đóng gói .zip để bạn up Drive!"
        )
        lbl_tr_hint.setWordWrap(True)
        lbl_tr_hint.setStyleSheet("color: #94A3B8; font-size: 11px;")
        tr_form.addRow("", lbl_tr_hint)

        self.btn_start_train = QPushButton("🔥 Bắt Đầu Train Giọng Tự Động (1-Click)")
        self.btn_start_train.setMinimumHeight(38)
        self.btn_start_train.setStyleSheet(
            "QPushButton { background-color: #2563EB; color: white; font-weight: 700; border-radius: 6px; padding: 6px 14px; }"
            "QPushButton:hover { background-color: #1D4ED8; }"
            "QPushButton:disabled { background-color: #334155; color: #94A3B8; }"
        )
        self.btn_start_train.clicked.connect(self._on_start_train)
        tr_form.addRow("", self.btn_start_train)
        t2_lay.addWidget(tr_box)

        self.prg_train = QProgressBar()
        self.prg_train.setRange(0, 100)
        self.prg_train.setValue(0)
        t2_lay.addWidget(self.prg_train)

        self.txt_train_log = QPlainTextEdit()
        self.txt_train_log.setReadOnly(True)
        self.txt_train_log.setPlaceholderText("Tiến trình train 6 bước tự động sẽ hiển thị trực tiếp tại đây...")
        t2_lay.addWidget(self.txt_train_log, 1)

        self.tabs.addTab(tab2, "🔥 Train Giọng Mới (1-Click)")

        # Bottom Close / Save bar
        bot = QHBoxLayout()
        self.lbl_status = QLabel("Sẵn sàng.")
        self.lbl_status.setStyleSheet("color: #94A3B8; font-size: 12px;")
        btn_close = QPushButton("Lưu & Đóng")
        btn_close.setFixedWidth(120)
        btn_close.clicked.connect(self.accept)
        bot.addWidget(self.lbl_status, 1)
        bot.addWidget(btn_close)
        root.addLayout(bot)

    def _reload_list(self):
        self.lst_voices.clear()
        for v in list_gptsovits_voices():
            if v["ready"] and v["has_trained_weights"]:
                badge = "✅ Sẵn sàng dùng ngay"
            elif v["ready"]:
                badge = "✅ Có mẫu ref (base weights)"
            elif v["drive_url"]:
                badge = "☁️ Tự tải từ Drive khi chạy"
            else:
                badge = "⚠️ Thiếu file ref.wav"
            item = QListWidgetItem(f"{v['name']}  [{v['language']}]  —  {badge}")
            item.setData(Qt.ItemDataRole.UserRole, v["id"])
            self.lst_voices.addItem(item)

    def _pick_gsv_dir(self):
        path = QFileDialog.getExistingDirectory(self, "Chọn thư mục giải nén GPT-SoVITS (có file api_v2.py)")
        if path:
            self.edt_gsv_dir.setText(path)
            ok, msg = is_valid_gptsovits_dir(path)
            self.lbl_status.setText(("✅ " if ok else "⚠️ ") + msg)

    def _on_start_server(self):
        gsv_dir = self.get_gptsovits_dir()
        ok_dir, msg_dir = is_valid_gptsovits_dir(gsv_dir)
        if not ok_dir:
            QMessageBox.warning(self, "Chưa chọn thư mục GPT-SoVITS", msg_dir)
            return
        self.btn_start_srv.setEnabled(False)
        self.btn_start_srv.setText("⏳ Đang bật...")
        self.lbl_status.setText("🚀 Đang khởi động GPT-SoVITS API Server (api_v2.py)...")
        self._srv_worker = _StartServerWorker(gsv_dir, self.get_api_url())
        self._srv_worker.finished_res.connect(self._on_start_server_done)
        self._srv_worker.start()

    def _on_start_server_done(self, ok: bool, msg: str):
        self.btn_start_srv.setEnabled(True)
        self.btn_start_srv.setText("🚀 Bật Server Giọng")
        self.lbl_status.setText(("✅ " if ok else "❌ ") + msg)
        if ok:
            QMessageBox.information(self, "Server Giọng Sẵn Sàng", msg)
        else:
            QMessageBox.warning(self, "Không bật được Server", msg)

    def _on_stop_server(self):
        if stop_local_gptsovits_server():
            self.lbl_status.setText("⏹ Đã tắt GPT-SoVITS Server chạy nền.")
        else:
            self.lbl_status.setText("ℹ️ Không có tiến trình Server nào do tool mở đang chạy.")

    def _on_test_server(self):
        ok, msg = test_gptsovits_connection(self.get_api_url())
        self.lbl_status.setText(("✅ " if ok else "❌ ") + msg)
        (QMessageBox.information if ok else QMessageBox.warning)(self, "Kiểm tra Server Giọng", msg)

    def _pick_quick_zip(self):
        path, _ = QFileDialog.getOpenFileName(self, "Chọn gói giọng đã train (.zip)", "", "ZIP Archive (*.zip)")
        if path:
            self.edt_quick_src.setText(path)
            if not self.edt_quick_name.text().strip():
                self.edt_quick_name.setText(Path(path).stem)

    def _on_quick_add(self):
        src = self.edt_quick_src.text().strip()
        if not src:
            QMessageBox.warning(self, "Thiếu gói giọng", "Hãy dán Link Google Drive (.zip) hoặc chọn 1 file .zip trên máy.")
            return
        is_url = src.lower().startswith(("http://", "https://"))
        name = self.edt_quick_name.text().strip()
        if not name:
            name = Path(src).stem if not is_url else f"Voice_{len(list_gptsovits_voices()) + 1:02d}"
        lang = str(self.cmb_quick_lang.currentData() or "en")

        self.btn_quick_add.setEnabled(False)
        self.lbl_status.setText("⏳ Đang nạp gói giọng & tự nhận diện câu mẫu...")
        try:
            pack = save_gptsovits_voice_pack(
                name=name,
                language=lang,
                drive_url=src if is_url else "",
                zip_path="" if is_url else src,
            )
        except Exception as exc:
            self.btn_quick_add.setEnabled(True)
            QMessageBox.critical(self, "Lỗi thêm giọng", str(exc))
            return
        self.btn_quick_add.setEnabled(True)

        self.edt_quick_src.clear()
        self.edt_quick_name.clear()
        self._reload_list()

        if is_url and not pack.get("ready"):
            self._start_drive_sync(str(pack.get("id") or ""))
        else:
            self.lbl_status.setText(f"✅ Đã thêm giọng '{pack.get('name', name)}' — sẵn sàng dùng ngay!")
            QMessageBox.information(self, "Thêm giọng thành công", f"Giọng '{pack.get('name', name)}' đã sẵn sàng dùng trong ReviewVideo Pro!")

    def _on_sync_selected(self):
        item = self.lst_voices.currentItem()
        if not item:
            QMessageBox.information(self, "Chọn giọng", "Hãy chọn 1 giọng trong danh sách trước.")
            return
        self._start_drive_sync(str(item.data(Qt.ItemDataRole.UserRole) or ""))

    def _start_drive_sync(self, voice_id: str):
        if not voice_id:
            return
        self.btn_sync_drive.setEnabled(False)
        self.lbl_status.setText("☁️ Đang tải gói giọng từ Google Drive về máy & tự nhận câu mẫu...")
        self._sync_worker = _DriveSyncWorker(voice_id)
        self._sync_worker.finished_ok.connect(self._on_sync_ok)
        self._sync_worker.failed.connect(self._on_sync_err)
        self._sync_worker.start()

    def _on_sync_ok(self, pack: dict[str, Any]):
        self.btn_sync_drive.setEnabled(True)
        self._reload_list()
        self.lbl_status.setText(f"✅ Đã tải xong giọng '{pack.get('name', '')}' — sẵn sàng dùng ngay!")
        QMessageBox.information(self, "Tải giọng thành công", f"Giọng '{pack.get('name', '')}' đã tải xong từ Drive và sẵn sàng dùng!")

    def _on_sync_err(self, err: str):
        self.btn_sync_drive.setEnabled(True)
        self.lbl_status.setText(f"❌ Lỗi tải Drive: {err[:100]}")
        QMessageBox.warning(self, "Lỗi tải từ Google Drive", err)

    def _open_voices_folder(self):
        VOICES_ROOT.mkdir(parents=True, exist_ok=True)
        os.startfile(str(VOICES_ROOT))

    def _on_delete_selected(self):
        item = self.lst_voices.currentItem()
        if not item:
            return
        vid = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if QMessageBox.question(self, "Xóa giọng", f"Xóa gói giọng '{item.text()}'?") == QMessageBox.StandardButton.Yes:
            delete_gptsovits_voice_pack(vid)
            self._reload_list()
            self.lbl_status.setText("🗑️ Đã xóa gói giọng.")

    def _pick_train_media(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn file âm thanh hoặc video chứa giọng mẫu (3–10 phút)",
            "",
            "Audio/Video (*.mp3 *.wav *.m4a *.flac *.mp4 *.mkv *.mov);;All (*.*)",
        )
        if path:
            self.edt_train_src.setText(path)
            if not self.edt_train_name.text().strip():
                self.edt_train_name.setText(Path(path).stem[:32])

    def _on_start_train(self):
        gsv_dir = self.get_gptsovits_dir()
        ok_dir, msg_dir = is_valid_gptsovits_dir(gsv_dir)
        if not ok_dir:
            QMessageBox.warning(
                self,
                "Chưa chọn thư mục GPT-SoVITS",
                msg_dir + "\n\nHãy bấm '📥 Tải GPT-SoVITS' ở góc trên, giải nén ra ổ E: rồi bấm '📁 Chọn thư mục'.",
            )
            return
        name = self.edt_train_name.text().strip()
        src = self.edt_train_src.text().strip()
        if not name or not src:
            QMessageBox.warning(self, "Thiếu thông tin", "Hãy nhập Tên giọng mới và chọn File âm thanh/video (hoặc dán link YouTube).")
            return

        self.btn_start_train.setEnabled(False)
        self.prg_train.setValue(2)
        self.txt_train_log.clear()
        self.lbl_status.setText(f"🔥 Đang train giọng '{name}' tự động trên GPU...")
        self._train_worker = _TrainVoiceWorker(
            voice_name=name,
            source_input=src,
            gptsovits_dir=gsv_dir,
            language=str(self.cmb_train_lang.currentData() or "en"),
        )
        self._train_worker.progress.connect(self._on_train_progress)
        self._train_worker.log_line.connect(self.txt_train_log.appendPlainText)
        self._train_worker.finished_ok.connect(self._on_train_ok)
        self._train_worker.failed.connect(self._on_train_err)
        self._train_worker.start()

    def _on_train_progress(self, pct: int, msg: str):
        self.prg_train.setValue(max(0, min(100, int(pct))))
        self.lbl_status.setText(msg)

    def _on_train_ok(self, res: dict[str, Any]):
        self.btn_start_train.setEnabled(True)
        self.prg_train.setValue(100)
        self._reload_list()
        pack = res.get("pack") or {}
        drive_zip = str(res.get("drive_zip") or "")
        self.lbl_status.setText(f"✅ Train xong giọng '{pack.get('name', '')}'!")
        ans = QMessageBox.question(
            self,
            "🎉 Train Giọng Hoàn Tất!",
            f"Giọng '{pack.get('name', '')}' đã được cài sẵn vào ReviewVideo Pro — bạn có thể chọn dùng ngay!\n\n"
            f"Tool cũng đã nén sẵn file chia sẻ cho Google Drive:\n{drive_zip}\n\n"
            "Mở thư mục chứa file .zip này ngay bây giờ?",
        )
        if ans == QMessageBox.StandardButton.Yes and drive_zip:
            os.startfile(str(Path(drive_zip).parent))

    def _on_train_err(self, err: str):
        self.btn_start_train.setEnabled(True)
        self.lbl_status.setText("❌ Train thất bại — xem chi tiết trong khung log.")
        self.txt_train_log.appendPlainText(f"\n❌ LỖI: {err}")
        QMessageBox.critical(self, "Lỗi Train Giọng", err)
