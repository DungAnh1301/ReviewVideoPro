"""CapCut-style Interactive Frame & Transform Studio Dialog.

Lets the user pick any canvas aspect ratio (16:9, 9:16, 3:4, 4:3, 1:1, 4:5, Custom),
visually drag/resize a horizontal 16:9 video inside the canvas with live corner handles,
fine-tune Scale X/Y, Uniform Scale, Position X/Y, Rotation, Flip, and Background mode,
and save directly to config.json for BOTH direct MP4 export and CapCut PC Draft export.
"""

from __future__ import annotations

import math
import os
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

RATIO_PRESETS: list[tuple[str, str, int, int]] = [
    ("16:9  (Ngang YouTube • 1920×1080)", "16:9", 1920, 1080),
    ("9:16  (Dọc Shorts/TikTok • 1080×1920)", "9:16", 1080, 1920),
    ("3:4   (Đứng 3:4 kiểu CapCut • 1440×1920)", "3:4", 1440, 1920),
    ("4:3   (Ngang cổ điển • 1440×1080)", "4:3", 1440, 1080),
    ("1:1   (Vuông • 1080×1080)", "1:1", 1080, 1080),
    ("4:5   (Dọc Instagram/FB • 1080×1350)", "4:5", 1080, 1350),
    ("Tùy chỉnh (Custom)", "custom", 1920, 1080),
]


def default_frame_transform() -> dict[str, Any]:
    return {
        "ratio": "16:9",
        "canvas_w": 1920,
        "canvas_h": 1080,
        "scale_x": 100.0,
        "scale_y": 100.0,
        "uniform_scale": True,
        "pos_x": 0.0,
        "pos_y": 0.0,
        "rotation": 0.0,
        "flip_h": False,
        "flip_v": False,
        "bg_mode": "black",  # black | blur
    }


def normalize_frame_transform(raw: dict[str, Any] | None) -> dict[str, Any]:
    base = default_frame_transform()
    if not isinstance(raw, dict):
        return base
    out = dict(base)
    out["ratio"] = str(raw.get("ratio") or "16:9")
    out["canvas_w"] = max(320, min(3840, int(raw.get("canvas_w") or 1920)))
    out["canvas_h"] = max(320, min(3840, int(raw.get("canvas_h") or 1080)))
    # Keep even dimensions for H.264/NVENC
    out["canvas_w"] -= out["canvas_w"] % 2
    out["canvas_h"] -= out["canvas_h"] % 2
    out["scale_x"] = max(10.0, min(400.0, float(raw.get("scale_x") or 100.0)))
    out["scale_y"] = max(10.0, min(400.0, float(raw.get("scale_y") or 100.0)))
    out["uniform_scale"] = bool(raw.get("uniform_scale", True))
    out["pos_x"] = max(-3000.0, min(3000.0, float(raw.get("pos_x") or 0.0)))
    out["pos_y"] = max(-3000.0, min(3000.0, float(raw.get("pos_y") or 0.0)))
    out["rotation"] = max(-180.0, min(180.0, float(raw.get("rotation") or 0.0)))
    out["flip_h"] = bool(raw.get("flip_h", False))
    out["flip_v"] = bool(raw.get("flip_v", False))
    out["bg_mode"] = "blur" if str(raw.get("bg_mode") or "black").lower() == "blur" else "black"
    return out


def format_frame_summary(ft: dict[str, Any] | None) -> str:
    cfg = normalize_frame_transform(ft)
    return (
        f"{cfg['ratio']} ({cfg['canvas_w']}×{cfg['canvas_h']})  •  "
        f"Zoom {cfg['scale_x']:.0f}%×{cfg['scale_y']:.0f}%  •  "
        f"Vị trí X:{cfg['pos_x']:.0f} Y:{cfg['pos_y']:.0f}"
    )


def compute_base_fit(canvas_w: float, canvas_h: float, src_w: float = 1920.0, src_h: float = 1080.0) -> tuple[float, float]:
    """Match CapCut's exact 100% scale baseline: fit source inside canvas preserving aspect ratio."""
    ar = src_w / max(1.0, src_h)
    if canvas_w / max(1.0, canvas_h) > ar:
        fit_h = canvas_h
        fit_w = fit_h * ar
    else:
        fit_w = canvas_w
        fit_h = fit_w / ar
    return fit_w, fit_h


class InteractiveFrameCanvas(QWidget):
    """Live CapCut-style preview canvas with mouse drag & corner resize handles."""

    transform_changed = Signal(dict)

    def __init__(self, state: dict[str, Any], parent: QWidget | None = None):
        super().__init__(parent)
        self.state = normalize_frame_transform(state)
        self.sample_pixmap: QPixmap | None = None
        self.src_w = 1920.0
        self.src_h = 1080.0
        self._drag_mode: str = ""  # "move" | "tl" | "tr" | "bl" | "br"
        self._drag_start_mouse = QPointF()
        self._drag_start_state: dict[str, Any] = {}
        self.setMinimumSize(460, 440)
        self.setMouseTracking(True)

    def set_state(self, state: dict[str, Any]) -> None:
        self.state = normalize_frame_transform(state)
        self.update()

    def set_sample_pixmap(self, pix: QPixmap | None) -> None:
        self.sample_pixmap = pix
        if pix and not pix.isNull():
            self.src_w = float(pix.width())
            self.src_h = float(pix.height())
        else:
            self.src_w = 1920.0
            self.src_h = 1080.0
        self.update()

    def _canvas_rect(self) -> tuple[QRectF, float]:
        pad = 28.0
        avail_w = max(80.0, self.width() - pad * 2)
        avail_h = max(80.0, self.height() - pad * 2)
        cw = float(self.state["canvas_w"])
        ch = float(self.state["canvas_h"])
        scale = min(avail_w / cw, avail_h / ch)
        rw = cw * scale
        rh = ch * scale
        rx = (self.width() - rw) / 2.0
        ry = (self.height() - rh) / 2.0
        return QRectF(rx, ry, rw, rh), scale

    def _video_rect(self) -> QRectF:
        c_rect, px_scale = self._canvas_rect()
        cw = float(self.state["canvas_w"])
        ch = float(self.state["canvas_h"])
        fit_w, fit_h = compute_base_fit(cw, ch, self.src_w, self.src_h)
        vw = fit_w * (self.state["scale_x"] / 100.0) * px_scale
        vh = fit_h * (self.state["scale_y"] / 100.0) * px_scale

        # Match CapCut coordinate math: transform.x = pos_x / canvas_w -> pixel shift = (pos_x / 2)
        cx = c_rect.center().x() + (self.state["pos_x"] / 2.0) * px_scale
        cy = c_rect.center().y() - (self.state["pos_y"] / 2.0) * px_scale
        return QRectF(cx - vw / 2.0, cy - vh / 2.0, vw, vh)

    def _corner_handles(self, v_rect: QRectF) -> dict[str, QPointF]:
        return {
            "tl": v_rect.topLeft(),
            "tr": v_rect.topRight(),
            "bl": v_rect.bottomLeft(),
            "br": v_rect.bottomRight(),
        }

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        # Workspace background
        p.fillRect(self.rect(), QColor("#0d1017"))

        c_rect, _px_scale = self._canvas_rect()

        # Canvas background
        p.save()
        p.setClipRect(c_rect)
        if self.state.get("bg_mode") == "blur":
            p.fillRect(c_rect, QColor("#1b2234"))
            if self.sample_pixmap and not self.sample_pixmap.isNull():
                p.setOpacity(0.28)
                p.drawPixmap(c_rect.toRect(), self.sample_pixmap)
                p.setOpacity(1.0)
        else:
            p.fillRect(c_rect, QColor("#000000"))

        # Draw video inside canvas clip
        v_rect = self._video_rect()
        p.save()
        p.translate(v_rect.center())
        if self.state.get("rotation", 0.0):
            p.rotate(float(self.state["rotation"]))
        sx = -1.0 if self.state.get("flip_h") else 1.0
        sy = -1.0 if self.state.get("flip_v") else 1.0
        if sx != 1.0 or sy != 1.0:
            p.scale(sx, sy)
        local_r = QRectF(-v_rect.width() / 2.0, -v_rect.height() / 2.0, v_rect.width(), v_rect.height())

        if self.sample_pixmap and not self.sample_pixmap.isNull():
            p.drawPixmap(local_r.toRect(), self.sample_pixmap)
        else:
            # Crisp 16:9 placeholder frame with safe-zone grid
            p.fillRect(local_r, QColor("#1e293b"))
            p.setPen(QPen(QColor("#334155"), 1, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(local_r.left(), 0), QPointF(local_r.right(), 0))
            p.drawLine(QPointF(0, local_r.top()), QPointF(0, local_r.bottom()))
            p.setPen(QColor("#cbd5e1"))
            p.drawText(
                local_r,
                Qt.AlignmentFlag.AlignCenter,
                f"VIDEO NGANG 16:9\n{int(self.src_w)}×{int(self.src_h)}\n(Kéo chuột để chỉnh vị trí)",
            )
        p.restore()

        # Center snap guides when close to center
        if abs(self.state["pos_x"]) < 8.0:
            p.setPen(QPen(QColor("#38bdf8"), 1, Qt.PenStyle.DotLine))
            p.drawLine(QPointF(c_rect.center().x(), c_rect.top()), QPointF(c_rect.center().x(), c_rect.bottom()))
        if abs(self.state["pos_y"]) < 8.0:
            p.setPen(QPen(QColor("#38bdf8"), 1, Qt.PenStyle.DotLine))
            p.drawLine(QPointF(c_rect.left(), c_rect.center().y()), QPointF(c_rect.right(), c_rect.center().y()))
        p.restore()

        # Canvas border (subtle cyan/gray)
        p.setPen(QPen(QColor("#475569"), 1.5))
        p.drawRect(c_rect)

        # Video bounding box + white CapCut-style corner handles (drawn outside clip so always visible!)
        p.setPen(QPen(QColor("#e2e8f0"), 1.5))
        p.drawRect(v_rect)
        p.setBrush(QBrush(QColor("#ffffff")))
        p.setPen(QPen(QColor("#0f172a"), 1.5))
        for pt in self._corner_handles(v_rect).values():
            p.drawEllipse(pt, 5.5, 5.5)

        # Top canvas badge
        badge = f"Khung xuất: {self.state['ratio']}  ({self.state['canvas_w']}×{self.state['canvas_h']})"
        p.setPen(QColor("#94a3b8"))
        p.drawText(QRectF(c_rect.left(), 4, c_rect.width(), 20), Qt.AlignmentFlag.AlignCenter, badge)

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pt = event.position()
        v_rect = self._video_rect()
        for name, hpt in self._corner_handles(v_rect).items():
            if math.hypot(pt.x() - hpt.x(), pt.y() - hpt.y()) <= 12.0:
                self._drag_mode = name
                self._drag_start_mouse = pt
                self._drag_start_state = dict(self.state)
                return
        if v_rect.contains(pt):
            self._drag_mode = "move"
            self._drag_start_mouse = pt
            self._drag_start_state = dict(self.state)

    def mouseMoveEvent(self, event) -> None:
        pt = event.position()
        if not self._drag_mode:
            v_rect = self._video_rect()
            on_handle = any(
                math.hypot(pt.x() - hpt.x(), pt.y() - hpt.y()) <= 12.0
                for hpt in self._corner_handles(v_rect).values()
            )
            if on_handle:
                self.setCursor(Qt.CursorShape.SizeFDiagCursor)
            elif v_rect.contains(pt):
                self.setCursor(Qt.CursorShape.OpenHandCursor)
            else:
                self.setCursor(Qt.CursorShape.ArrowCursor)
            return

        _c_rect, px_scale = self._canvas_rect()
        dx = pt.x() - self._drag_start_mouse.x()
        dy = pt.y() - self._drag_start_mouse.y()

        if self._drag_mode == "move":
            new_x = self._drag_start_state["pos_x"] + (dx / max(0.01, px_scale)) * 2.0
            new_y = self._drag_start_state["pos_y"] - (dy / max(0.01, px_scale)) * 2.0
            # Soft snap to 0
            if abs(new_x) < 12.0:
                new_x = 0.0
            if abs(new_y) < 12.0:
                new_y = 0.0
            self.state["pos_x"] = round(max(-3000.0, min(3000.0, new_x)), 1)
            self.state["pos_y"] = round(max(-3000.0, min(3000.0, new_y)), 1)
        else:
            # Corner drag scale
            sign_x = 1.0 if self._drag_mode in ("tr", "br") else -1.0
            sign_y = 1.0 if self._drag_mode in ("bl", "br") else -1.0
            cw = float(self.state["canvas_w"])
            ch = float(self.state["canvas_h"])
            fit_w, fit_h = compute_base_fit(cw, ch, self.src_w, self.src_h)
            dsx = (dx * sign_x * 2.0) / max(1.0, fit_w * px_scale) * 100.0
            dsy = (dy * sign_y * 2.0) / max(1.0, fit_h * px_scale) * 100.0
            if self.state.get("uniform_scale", True):
                delta = (dsx + dsy) / 2.0
                ns = round(max(10.0, min(400.0, self._drag_start_state["scale_x"] + delta)), 1)
                self.state["scale_x"] = ns
                self.state["scale_y"] = ns
            else:
                self.state["scale_x"] = round(max(10.0, min(400.0, self._drag_start_state["scale_x"] + dsx)), 1)
                self.state["scale_y"] = round(max(10.0, min(400.0, self._drag_start_state["scale_y"] + dsy)), 1)

        self.update()
        self.transform_changed.emit(dict(self.state))

    def mouseReleaseEvent(self, _event) -> None:
        self._drag_mode = ""


class FrameStudioDialog(QDialog):
    """CapCut-style Frame & Transform editor dialog (supports live video frame scrubbing!)."""

    def __init__(
        self,
        initial_transform: dict[str, Any] | None = None,
        parent: QWidget | None = None,
        sample_video_path: str = "",
        confirm_label: str = "💾  Lưu Khung Hình",
    ):
        super().__init__(parent)
        self.setWindowTitle("Chỉnh Khung Hình & Vị Trí Video (Kiểu CapCut)")
        self.resize(1040, 680)
        self.setMinimumSize(880, 580)
        self._state = normalize_frame_transform(initial_transform)
        self._confirm_label = confirm_label
        self._video_path = ""
        self._video_total_frames = 0
        self._video_fps = 30.0
        self._syncing = False
        self._build_ui()
        self._load_state_to_controls()
        if sample_video_path and os.path.isfile(sample_video_path):
            self._load_video_for_preview(sample_video_path)

    def result_transform(self) -> dict[str, Any]:
        return normalize_frame_transform(self._state)

    def _build_ui(self) -> None:
        self.setStyleSheet("""
            QDialog { background-color: #0b0d12; color: #e2e8f0; }
            QFrame#Panel { background-color: #131620; border: 1px solid #222738; border-radius: 10px; }
            QLabel { color: #cbd5e1; font-size: 12.5px; }
            QLabel#Title { color: #f8fafc; font-size: 14px; font-weight: 700; }
            QComboBox, QSpinBox, QDoubleSpinBox {
                background-color: #0b0d12; border: 1px solid #262c3d; border-radius: 6px;
                padding: 5px 8px; color: #f1f5f9;
            }
            QPushButton {
                background-color: #1e2433; border: 1px solid #2e364c; border-radius: 6px;
                padding: 6px 12px; color: #e2e8f0; font-weight: 600;
            }
            QPushButton:hover { background-color: #283044; }
            QPushButton#SaveBtn { background-color: #10b981; border: none; color: #04130d; font-weight: 700; padding: 8px 18px; }
            QPushButton#SaveBtn:hover { background-color: #059669; color: #ffffff; }
        """)
        root = QHBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(14)

        # LEFT: Live Interactive Canvas + Preview Loader
        left_box = QVBoxLayout()
        left_box.setSpacing(8)
        self.canvas = InteractiveFrameCanvas(self._state, self)
        self.canvas.transform_changed.connect(self._on_canvas_dragged)
        left_box.addWidget(self.canvas, 1)

        # Video scrub bar (shown when a real video is loaded so user can preview any scene!)
        self.scrub_widget = QWidget()
        sc_row = QHBoxLayout(self.scrub_widget)
        sc_row.setContentsMargins(0, 0, 0, 0)
        sc_row.setSpacing(8)
        self.lbl_scrub = QLabel("Xem cảnh tại: 00:00")
        self.lbl_scrub.setFixedWidth(135)
        self.sld_scrub = QSlider(Qt.Orientation.Horizontal)
        self.sld_scrub.setRange(0, 100)
        self.sld_scrub.setValue(25)
        self.sld_scrub.sliderReleased.connect(self._on_scrub_video)
        self.sld_scrub.valueChanged.connect(self._on_scrub_label)
        sc_row.addWidget(self.lbl_scrub)
        sc_row.addWidget(self.sld_scrub, 1)
        self.scrub_widget.setVisible(False)
        left_box.addWidget(self.scrub_widget)

        prev_row = QHBoxLayout()
        btn_load_sample = QPushButton("📷 Nạp ảnh / khung video mẫu")
        btn_load_sample.clicked.connect(self._pick_sample_media)
        btn_fit = QPushButton("Vừa khung")
        btn_fit.clicked.connect(self._apply_fit)
        btn_fill = QPushButton("Tràn khung")
        btn_fill.clicked.connect(self._apply_fill)
        btn_center = QPushButton("Căn giữa")
        btn_center.clicked.connect(self._apply_center)
        btn_reset = QPushButton("↺ Reset")
        btn_reset.clicked.connect(self._apply_reset)
        prev_row.addWidget(btn_load_sample)
        prev_row.addStretch()
        prev_row.addWidget(btn_fit)
        prev_row.addWidget(btn_fill)
        prev_row.addWidget(btn_center)
        prev_row.addWidget(btn_reset)
        left_box.addLayout(prev_row)
        root.addLayout(left_box, 60)

        # RIGHT: CapCut-style Transform Inspector
        panel = QFrame()
        panel.setObjectName("Panel")
        pl = QVBoxLayout(panel)
        pl.setContentsMargins(16, 16, 16, 16)
        pl.setSpacing(11)

        t1 = QLabel("Tỷ Lệ Khung Hình (Canvas)")
        t1.setObjectName("Title")
        pl.addWidget(t1)

        self.cmb_ratio = QComboBox()
        for label, code, w, h in RATIO_PRESETS:
            self.cmb_ratio.addItem(label, (code, w, h))
        self.cmb_ratio.currentIndexChanged.connect(self._on_ratio_changed)
        pl.addWidget(self.cmb_ratio)

        wh_row = QHBoxLayout()
        wh_row.addWidget(QLabel("Rộng:"))
        self.spn_cw = QSpinBox()
        self.spn_cw.setRange(320, 3840)
        self.spn_cw.setSingleStep(16)
        self.spn_cw.valueChanged.connect(self._on_controls_changed)
        wh_row.addWidget(self.spn_cw)
        wh_row.addWidget(QLabel("Cao:"))
        self.spn_ch = QSpinBox()
        self.spn_ch.setRange(320, 3840)
        self.spn_ch.setSingleStep(16)
        self.spn_ch.valueChanged.connect(self._on_controls_changed)
        wh_row.addWidget(self.spn_ch)
        pl.addLayout(wh_row)

        t2 = QLabel("Biến Đổi (Kiểu CapCut)")
        t2.setObjectName("Title")
        pl.addWidget(t2)

        # Scale X
        pl.addWidget(QLabel("Thu phóng chiều ngang (%)"))
        sx_row = QHBoxLayout()
        self.sld_sx = QSlider(Qt.Orientation.Horizontal)
        self.sld_sx.setRange(10, 400)
        self.sld_sx.valueChanged.connect(self._on_slider_sx)
        self.spn_sx = QDoubleSpinBox()
        self.spn_sx.setRange(10.0, 400.0)
        self.spn_sx.setDecimals(1)
        self.spn_sx.setSuffix("%")
        self.spn_sx.setFixedWidth(86)
        self.spn_sx.valueChanged.connect(self._on_spin_sx)
        sx_row.addWidget(self.sld_sx, 1)
        sx_row.addWidget(self.spn_sx)
        pl.addLayout(sx_row)

        # Scale Y
        pl.addWidget(QLabel("Thu phóng chiều dọc (%)"))
        sy_row = QHBoxLayout()
        self.sld_sy = QSlider(Qt.Orientation.Horizontal)
        self.sld_sy.setRange(10, 400)
        self.sld_sy.valueChanged.connect(self._on_slider_sy)
        self.spn_sy = QDoubleSpinBox()
        self.spn_sy.setRange(10.0, 400.0)
        self.spn_sy.setDecimals(1)
        self.spn_sy.setSuffix("%")
        self.spn_sy.setFixedWidth(86)
        self.spn_sy.valueChanged.connect(self._on_spin_sy)
        sy_row.addWidget(self.sld_sy, 1)
        sy_row.addWidget(self.spn_sy)
        pl.addLayout(sy_row)

        self.chk_uniform = QCheckBox("Thu phóng đồng nhất (khóa ngang = dọc)")
        self.chk_uniform.toggled.connect(self._on_controls_changed)
        pl.addWidget(self.chk_uniform)

        # Position X / Y
        pos_row = QHBoxLayout()
        pos_row.addWidget(QLabel("Vị trí X:"))
        self.spn_px = QDoubleSpinBox()
        self.spn_px.setRange(-3000.0, 3000.0)
        self.spn_px.setDecimals(1)
        self.spn_px.setSingleStep(10.0)
        self.spn_px.valueChanged.connect(self._on_controls_changed)
        pos_row.addWidget(self.spn_px)
        pos_row.addWidget(QLabel("Y:"))
        self.spn_py = QDoubleSpinBox()
        self.spn_py.setRange(-3000.0, 3000.0)
        self.spn_py.setDecimals(1)
        self.spn_py.setSingleStep(10.0)
        self.spn_py.valueChanged.connect(self._on_controls_changed)
        pos_row.addWidget(self.spn_py)
        pl.addLayout(pos_row)

        # Rotation & Flip
        rot_row = QHBoxLayout()
        rot_row.addWidget(QLabel("Xoay (°):"))
        self.spn_rot = QDoubleSpinBox()
        self.spn_rot.setRange(-180.0, 180.0)
        self.spn_rot.setDecimals(1)
        self.spn_rot.setSuffix("°")
        self.spn_rot.valueChanged.connect(self._on_controls_changed)
        rot_row.addWidget(self.spn_rot)
        self.chk_fliph = QCheckBox("Lật ngang")
        self.chk_fliph.toggled.connect(self._on_controls_changed)
        self.chk_flipv = QCheckBox("Lật dọc")
        self.chk_flipv.toggled.connect(self._on_controls_changed)
        rot_row.addWidget(self.chk_fliph)
        rot_row.addWidget(self.chk_flipv)
        pl.addLayout(rot_row)

        # Background fill
        bg_row = QHBoxLayout()
        bg_row.addWidget(QLabel("Nền phần trống:"))
        self.cmb_bg = QComboBox()
        self.cmb_bg.addItem("Nền đen thuần (chuẩn CapCut)", "black")
        self.cmb_bg.addItem("Nền mờ từ chính video (Blur)", "blur")
        self.cmb_bg.currentIndexChanged.connect(self._on_controls_changed)
        bg_row.addWidget(self.cmb_bg, 1)
        pl.addLayout(bg_row)

        pl.addStretch()

        # Footer Save / Cancel
        foot = QHBoxLayout()
        btn_cancel = QPushButton("Hủy")
        btn_cancel.clicked.connect(self.reject)
        btn_save = QPushButton(self._confirm_label)
        btn_save.setObjectName("SaveBtn")
        btn_save.clicked.connect(self.accept)
        foot.addWidget(btn_cancel)
        foot.addStretch()
        foot.addWidget(btn_save)
        pl.addLayout(foot)

        root.addWidget(panel, 40)

    def _load_state_to_controls(self) -> None:
        self._syncing = True
        try:
            ratio = self._state["ratio"]
            idx = next((i for i, p in enumerate(RATIO_PRESETS) if p[1] == ratio), len(RATIO_PRESETS) - 1)
            self.cmb_ratio.setCurrentIndex(idx)
            self.spn_cw.setValue(int(self._state["canvas_w"]))
            self.spn_ch.setValue(int(self._state["canvas_h"]))
            self.sld_sx.setValue(int(round(self._state["scale_x"])))
            self.spn_sx.setValue(float(self._state["scale_x"]))
            self.sld_sy.setValue(int(round(self._state["scale_y"])))
            self.spn_sy.setValue(float(self._state["scale_y"]))
            self.chk_uniform.setChecked(bool(self._state["uniform_scale"]))
            self.spn_px.setValue(float(self._state["pos_x"]))
            self.spn_py.setValue(float(self._state["pos_y"]))
            self.spn_rot.setValue(float(self._state["rotation"]))
            self.chk_fliph.setChecked(bool(self._state["flip_h"]))
            self.chk_flipv.setChecked(bool(self._state["flip_v"]))
            b_idx = self.cmb_bg.findData(self._state["bg_mode"])
            self.cmb_bg.setCurrentIndex(b_idx if b_idx >= 0 else 0)
            self.canvas.set_state(self._state)
        finally:
            self._syncing = False

    def _on_ratio_changed(self) -> None:
        if self._syncing:
            return
        code, w, h = self.cmb_ratio.currentData()
        self._syncing = True
        try:
            self._state["ratio"] = code
            if code != "custom":
                self._state["canvas_w"] = w
                self._state["canvas_h"] = h
                self.spn_cw.setValue(w)
                self.spn_ch.setValue(h)
            self.canvas.set_state(self._state)
        finally:
            self._syncing = False

    def _on_slider_sx(self, val: int) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self.spn_sx.setValue(float(val))
            self._state["scale_x"] = float(val)
            if self.chk_uniform.isChecked():
                self.sld_sy.setValue(val)
                self.spn_sy.setValue(float(val))
                self._state["scale_y"] = float(val)
            self.canvas.set_state(self._state)
        finally:
            self._syncing = False

    def _on_spin_sx(self, val: float) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self.sld_sx.setValue(int(round(val)))
            self._state["scale_x"] = float(val)
            if self.chk_uniform.isChecked():
                self.sld_sy.setValue(int(round(val)))
                self.spn_sy.setValue(float(val))
                self._state["scale_y"] = float(val)
            self.canvas.set_state(self._state)
        finally:
            self._syncing = False

    def _on_slider_sy(self, val: int) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self.spn_sy.setValue(float(val))
            self._state["scale_y"] = float(val)
            if self.chk_uniform.isChecked():
                self.sld_sx.setValue(val)
                self.spn_sx.setValue(float(val))
                self._state["scale_x"] = float(val)
            self.canvas.set_state(self._state)
        finally:
            self._syncing = False

    def _on_spin_sy(self, val: float) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self.sld_sy.setValue(int(round(val)))
            self._state["scale_y"] = float(val)
            if self.chk_uniform.isChecked():
                self.sld_sx.setValue(int(round(val)))
                self.spn_sx.setValue(float(val))
                self._state["scale_x"] = float(val)
            self.canvas.set_state(self._state)
        finally:
            self._syncing = False

    def _on_controls_changed(self) -> None:
        if self._syncing:
            return
        self._state["canvas_w"] = int(self.spn_cw.value()) - (int(self.spn_cw.value()) % 2)
        self._state["canvas_h"] = int(self.spn_ch.value()) - (int(self.spn_ch.value()) % 2)
        self._state["uniform_scale"] = self.chk_uniform.isChecked()
        self._state["pos_x"] = float(self.spn_px.value())
        self._state["pos_y"] = float(self.spn_py.value())
        self._state["rotation"] = float(self.spn_rot.value())
        self._state["flip_h"] = self.chk_fliph.isChecked()
        self._state["flip_v"] = self.chk_flipv.isChecked()
        self._state["bg_mode"] = str(self.cmb_bg.currentData() or "black")
        self.canvas.set_state(self._state)

    def _on_canvas_dragged(self, new_state: dict[str, Any]) -> None:
        self._state = normalize_frame_transform(new_state)
        self._load_state_to_controls()

    def _apply_fit(self) -> None:
        self._state["scale_x"] = 100.0
        self._state["scale_y"] = 100.0
        self._state["pos_x"] = 0.0
        self._state["pos_y"] = 0.0
        self._load_state_to_controls()

    def _apply_fill(self) -> None:
        cw, ch = float(self._state["canvas_w"]), float(self._state["canvas_h"])
        fit_w, fit_h = compute_base_fit(cw, ch, self.canvas.src_w, self.canvas.src_h)
        fill_pct = round(max(cw / max(1.0, fit_w), ch / max(1.0, fit_h)) * 100.0, 1)
        self._state["scale_x"] = min(400.0, fill_pct)
        self._state["scale_y"] = min(400.0, fill_pct)
        self._state["pos_x"] = 0.0
        self._state["pos_y"] = 0.0
        self._load_state_to_controls()

    def _apply_center(self) -> None:
        self._state["pos_x"] = 0.0
        self._state["pos_y"] = 0.0
        self._load_state_to_controls()

    def _apply_reset(self) -> None:
        keep_ratio = self._state["ratio"]
        keep_w = self._state["canvas_w"]
        keep_h = self._state["canvas_h"]
        self._state = default_frame_transform()
        self._state["ratio"] = keep_ratio
        self._state["canvas_w"] = keep_w
        self._state["canvas_h"] = keep_h
        self._load_state_to_controls()

    def _load_video_for_preview(self, fp: str) -> None:
        try:
            import cv2

            cap = cv2.VideoCapture(fp)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            cap.release()
            if total <= 0:
                return
            self._video_path = fp
            self._video_total_frames = total
            self._video_fps = fps if fps > 0 else 30.0
            self.scrub_widget.setVisible(True)
            self.sld_scrub.setValue(25)
            self._grab_video_frame_at_pct(25)
        except Exception:
            pass

    def _grab_video_frame_at_pct(self, pct: int) -> None:
        if not self._video_path or self._video_total_frames <= 0:
            return
        try:
            import cv2

            frame_idx = max(0, min(self._video_total_frames - 1, int(self._video_total_frames * (pct / 100.0))))
            cap = cv2.VideoCapture(self._video_path)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, bgr = cap.read()
            cap.release()
            if ok and bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                img = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
                self.canvas.set_sample_pixmap(QPixmap.fromImage(img))
            sec = int(frame_idx / max(1.0, self._video_fps))
            self.lbl_scrub.setText(f"Xem cảnh tại: {sec // 60:02d}:{sec % 60:02d}")
        except Exception:
            pass

    def _on_scrub_label(self, pct: int) -> None:
        if self._video_total_frames > 0:
            sec = int((self._video_total_frames * (pct / 100.0)) / max(1.0, self._video_fps))
            self.lbl_scrub.setText(f"Xem cảnh tại: {sec // 60:02d}:{sec % 60:02d}")

    def _on_scrub_video(self) -> None:
        self._grab_video_frame_at_pct(self.sld_scrub.value())

    def _pick_sample_media(self) -> None:
        fp, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn ảnh hoặc video mẫu để xem trước khung hình",
            "",
            "Media (*.mp4 *.mkv *.mov *.jpg *.jpeg *.png *.webp);;All (*.*)",
        )
        if not fp or not os.path.isfile(fp):
            return
        ext = os.path.splitext(fp)[1].lower()
        if ext in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
            pix = QPixmap(fp)
            if not pix.isNull():
                self.scrub_widget.setVisible(False)
                self.canvas.set_sample_pixmap(pix)
            return
        self._load_video_for_preview(fp)
