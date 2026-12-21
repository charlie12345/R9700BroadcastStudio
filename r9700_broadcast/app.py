"""R9700 Broadcast Studio - commercial-grade Qt broadcast front end."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import asdict

import numpy as np
from PyQt6.QtCore import QObject, QPointF, QRect, QRectF, QRunnable, QSize, Qt, QThreadPool, QTimer, pyqtSignal
from PyQt6.QtGui import (QAction, QColor, QFont, QGuiApplication, QIcon, QImage, QKeySequence,
                         QPainter, QPen, QPixmap, QShortcut)
from PyQt6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QColorDialog, QComboBox, QDialog,
                             QDialogButtonBox, QFileDialog, QFormLayout, QFrame, QGridLayout,
                             QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListView, QListWidget,
                             QListWidgetItem, QMainWindow, QMenu, QPushButton, QScrollArea,
                             QSizePolicy, QSlider, QTabWidget, QVBoxLayout, QWidget)

from . import annotate as AN
from . import backgrounds as B
from . import icons as IC
from . import overlays as OV
from . import screencap
from . import uvc
from . import vertical as VT
from .effects import (CAMEO_FILLS, CAMEO_RINGS, CAMEO_SHAPES, Settings, cameo_center,
                      cameo_from_point)
from .matting import ENGINES
from .pipeline import PRESET_BY_KEY, PRESETS, LivePipeline
from .theme import ACCENT, AMBER, BG_ROOT, BORDER, GREEN, STYLE, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY
from .widgets import LevelBar, ProSlider, SectionCard, StatusPill, ToggleSwitch

CONFIG = os.path.join(os.environ.get("XDG_CONFIG_HOME", os.path.expanduser("~/.config")),
                      "r9700-broadcast", "config.json")
PLATE_CACHE_DIR = os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")),
                               "r9700-broadcast", "plates")
RECORD_DIR = os.environ.get("R9700_BROADCAST_RECORD_DIR") or os.path.expanduser("~/Videos/R9700 Broadcast")
PICTURES_DIR = os.path.expanduser("~/Pictures/R9700 Broadcast")

SPECIAL_TILES = [
    ("off", "Camera", "Raw camera passthrough (no keying)"),
    ("blur", "Studio Blur", "AI depth blur of your real room (halo-free)"),
    ("screen", "Share Screen", "Your full monitor behind you with live pointer"),
    ("window", "Share Window", "One window (browser, IDE, slides) behind you"),
    ("green", "Green Screen", "Broadcast chroma green for OBS / vMix keying"),
    ("blue", "Blue Screen", "Broadcast chroma blue screen"),
    ("transparent", "Transparent", "True RGBA alpha straight into OBS via PipeWire"),
    ("remove", "Solid Colour", "Clean studio backdrop colour"),
    ("matte", "Alpha Matte", "Black/white alpha channel output"),
]

LOOK_PRESETS = {
    "Natural": dict(exposure=0.0, contrast=1.0, saturation=1.0, temperature=0.0,
                    sharpen=0.0, skin_smooth=0.0, relight=0.0, vignette=0.0, denoise=0.0),
    "Broadcast": dict(exposure=0.08, contrast=1.08, saturation=1.08, temperature=0.05,
                      sharpen=0.28, skin_smooth=0.18, relight=0.18, vignette=0.12, denoise=0.15),
    "Cinema Warm": dict(exposure=0.02, contrast=1.14, saturation=1.06, temperature=0.28,
                        sharpen=0.20, skin_smooth=0.22, relight=0.14, vignette=0.28, denoise=0.20),
    "Low-Light": dict(exposure=0.35, contrast=1.05, saturation=1.04, temperature=0.08,
                      sharpen=0.18, skin_smooth=0.25, relight=0.35, vignette=0.10, denoise=0.55),
}

DEFAULT_SCENES = [
    {"name": "Studio Blur", "mode": "blur", "layout": "full", "blur_strength": 0.6},
    {"name": "OBS Alpha", "mode": "transparent", "layout": "full"},
    {"name": "Green Screen", "mode": "green", "layout": "full"},
    {"name": "Bubble Cam", "mode": "blur", "layout": "cameo", "cameo_shape": "circle",
     "cameo_size": 0.36, "cameo_x": 1.0, "cameo_y": 1.0},
]

SCENE_KEYS = ("mode", "layout", "cameo_shape", "cameo_size", "cameo_x", "cameo_y", "cameo_zoom",
              "cameo_fill", "cameo_ring", "cameo_border", "cameo_pop", "cameo_shadow",
              "blur_strength", "bg_blur", "bg_dim", "light_wrap", "color_match",
              "exposure", "contrast", "saturation", "temperature", "sharpen", "skin_smooth",
              "relight", "vignette", "denoise", "edge_refine", "spill_suppress",
              "lower_third_on", "lower_third_name", "lower_third_sub", "lower_third_style",
              "lower_third_pos", "auto_frame", "mirror")


def _icon(pm: QPixmap) -> QIcon:
    """Same pixmap for normal + selected, so Qt doesn't tint the selected thumbnail."""
    ic = QIcon()
    ic.addPixmap(pm, QIcon.Mode.Normal)
    ic.addPixmap(pm, QIcon.Mode.Selected)
    return ic


def _hint(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("hint")
    lab.setWordWrap(True)
    return lab


def _vdivider() -> QFrame:
    d = QFrame()
    d.setObjectName("divider")
    d.setFixedHeight(20)
    return d


def _plate_cache_path(uri: str | None, w: int, h: int) -> str | None:
    if not uri:
        return None
    key = hashlib.sha1(f"{uri}|{w}x{h}".encode()).hexdigest()[:16]
    return os.path.join(PLATE_CACHE_DIR, f"plate_{key}.pt")


def _open_folder(path: str):
    os.makedirs(path, exist_ok=True)
    try:
        subprocess.Popen(["xdg-open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:  # noqa: BLE001
        pass


class _ThumbJob(QRunnable):
    class Sig(QObject):
        done = pyqtSignal(str, QImage)

    def __init__(self, path):
        super().__init__()
        self.path = path
        self.sig = _ThumbJob.Sig()

    def run(self):
        t = B.thumbnail(self.path)
        if t is None:
            return
        h, w = t.shape[:2]
        self.sig.done.emit(self.path, QImage(t.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy())


# ---------------------------------------------------------------------------------------------
# Preview Viewport (Program / Before-After Split / Matte / Edge Check / Framing Grid)
# ---------------------------------------------------------------------------------------------
class PreviewView(QWidget):
    """Broadcast monitor viewport with checkerboard alpha, interactive cameo bubble, vertical 9:16
    crop box, drawing tools, and preview-only diagnostics (Split Compare, Matte, Edge Check, Grid)."""

    def __init__(self):
        super().__init__()
        self.img: QImage | None = None
        self.diag_bgra: np.ndarray | None = None   # raw BGR + refined Alpha (preview diagnostics only)
        self.alpha = False
        self.message = "Initializing R9700 Broadcast Engine…"
        self.preview_mode = "program"              # program | split | matte | edge
        self.show_grid = False
        self.split_x = 0.5                         # 0.05..0.95 for split compare
        self._split_drag = False
        self.setMinimumSize(640, 360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._checker = QPixmap(28, 28)
        self._checker.fill(QColor("#222633"))
        cp = QPainter(self._checker)
        cp.fillRect(0, 0, 14, 14, QColor("#2f3547"))
        cp.fillRect(14, 14, 14, 14, QColor("#2f3547"))
        cp.end()

        self.settings: Settings | None = None
        self.ann: AN.Annotator | None = None
        self._drawing = False
        self._text_edit = None
        self.on_cameo_moved = None
        self.on_cameo_resized = None
        self._r = QRect()
        self._drag = None
        self._hover = False
        self.vframe: VT.VerticalFrame | None = None
        self.vframe_size = None
        self.on_vframe_moved = None
        self._vdrag = None
        self.setMouseTracking(True)

    def _vrect(self):
        if self.vframe is None or self.img is None:
            return None
        return self.vframe.rect(self.img.width(), self.img.height(), self.vframe_size)

    def _vframe_hit(self, pt):
        r = self._vrect()
        return r is not None and pt is not None and r[0] <= pt[0] <= r[0] + r[2] and r[1] <= pt[1] <= r[1] + r[3]

    def _split_hit(self, pos) -> bool:
        if self.preview_mode != "split" or self._r.width() <= 0:
            return False
        sx = self._r.x() + self.split_x * self._r.width()
        return abs(pos.x() - sx) <= 14 and self._r.y() <= pos.y() <= self._r.bottom()

    def set_frame(self, img: QImage, alpha: bool):
        self.img, self.alpha, self.message = img, alpha, ""
        self.update()

    def set_diag(self, bgra: np.ndarray):
        self.diag_bgra = bgra

    def _to_img(self, pos):
        if self.img is None or self._r.width() <= 0:
            return None
        k = self.img.width() / self._r.width()
        return (pos.x() - self._r.x()) * k, (pos.y() - self._r.y()) * k

    def _cameo_hit(self, pt):
        s = self.settings
        if s is None or s.layout != "cameo" or self.img is None or pt is None:
            return False
        cx, cy, D = cameo_center(s, self.img.height(), self.img.width())
        r = D / 2 * 1.08
        if s.cameo_shape == "circle":
            return (pt[0] - cx) ** 2 + (pt[1] - cy) ** 2 <= r * r
        return abs(pt[0] - cx) <= r and abs(pt[1] - cy) <= r

    def _norm(self, pos):
        pt = self._to_img(pos)
        if pt is None:
            return None
        return (min(max(pt[0] / self.img.width(), 0.0), 1.0), min(max(pt[1] / self.img.height(), 0.0), 1.0))

    def _draw_tool(self):
        return self.ann is not None and self.ann.tool != "move"

    def _cursor_for_tool(self):
        t = self.ann.tool if self.ann else "move"
        if t in ("laser", "spotlight", "magnifier"):
            return Qt.CursorShape.BlankCursor
        if t == "text":
            return Qt.CursorShape.IBeamCursor
        if t == "eraser":
            return Qt.CursorShape.PointingHandCursor
        return Qt.CursorShape.CrossCursor if t != "move" else Qt.CursorShape.ArrowCursor

    def refresh_cursor(self):
        self.setCursor(self._cursor_for_tool())

    def _start_text(self, pos, n):
        if self._text_edit is not None:
            self._text_edit.deleteLater()
        ed = QLineEdit(self)
        ed.setPlaceholderText("Type, then Enter")
        ed.setStyleSheet(f"background: rgba(10,12,18,215); color: {self.ann.color}; font-size: 18px; "
                         f"font-weight: bold; border: 2px solid {ACCENT}; border-radius: 6px; padding: 3px 8px;")
        ed.setMinimumWidth(240)
        ed.move(int(pos.x()), int(pos.y()) - 20)
        ed.show()
        ed.setFocus()

        def done():
            if self._text_edit is ed:
                self.ann.add_text(n[0], n[1] + 0.012, ed.text())
                self._text_edit = None
                ed.deleteLater()
        ed.returnPressed.connect(done)
        ed.editingFinished.connect(done)
        self._text_edit = ed

    def leaveEvent(self, e):
        if self.ann is not None:
            self.ann.leave()
        super().leaveEvent(e)

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and self._split_hit(e.position()):
            self._split_drag = True
            self.setCursor(Qt.CursorShape.SplitHCursor)
            return
        pt = self._to_img(e.position())
        if self._draw_tool() and e.button() == Qt.MouseButton.LeftButton:
            n = self._norm(e.position())
            if n is None:
                return
            if self.ann.tool == "text":
                self._start_text(e.position(), n)
                return
            self._drawing = True
            self.ann.press(*n, constrain=bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier))
            return
        if self._draw_tool() and e.button() == Qt.MouseButton.RightButton:
            self.ann.undo()
            return
        if e.button() == Qt.MouseButton.LeftButton and self._cameo_hit(pt):
            cx, cy, _ = cameo_center(self.settings, self.img.height(), self.img.width())
            self._drag = (pt[0] - cx, pt[1] - cy)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            self.update()
        elif e.button() == Qt.MouseButton.LeftButton and self._vframe_hit(pt):
            W, H = self.img.width(), self.img.height()
            self._vdrag = (pt[0] - self.vframe.x * W, pt[1] - self.vframe.y * H)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        if self._split_drag and self._r.width() > 0:
            self.split_x = min(0.96, max(0.04, (e.position().x() - self._r.x()) / self._r.width()))
            self.update()
            return
        if self._draw_tool():
            n = self._norm(e.position())
            if n is not None:
                self.ann.move(*n, pressed=self._drawing,
                              constrain=bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier))
            return
        if self._split_hit(e.position()):
            self.setCursor(Qt.CursorShape.SplitHCursor)
            return
        pt = self._to_img(e.position())
        if self._drag is not None and pt is not None:
            s = self.settings
            s.cameo_x, s.cameo_y = cameo_from_point(s, self.img.height(), self.img.width(),
                                                    pt[0] - self._drag[0], pt[1] - self._drag[1])
            self.update()
            return
        if self._vdrag is not None and pt is not None:
            W, H = self.img.width(), self.img.height()
            vf = self.vframe
            vf.x, vf.y = (pt[0] - self._vdrag[0]) / W, (pt[1] - self._vdrag[1]) / H
            x0, y0, w, h = vf.rect(W, H, self.vframe_size)
            vf.x, vf.y = (x0 + w / 2) / W, (y0 + h / 2) / H
            if self.on_vframe_moved:
                self.on_vframe_moved(False)
            self.update()
            return
        hover = self._cameo_hit(pt) or (self._vframe_hit(pt) and not self._draw_tool())
        if hover != self._hover:
            self._hover = hover
            self.setCursor(Qt.CursorShape.OpenHandCursor if hover else Qt.CursorShape.ArrowCursor)
            self.update()
        elif not hover:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self, e):
        if self._split_drag:
            self._split_drag = False
            self.refresh_cursor()
            return
        if self._drawing:
            self._drawing = False
            n = self._norm(e.position())
            if n is not None:
                self.ann.release(*n)
            return
        if self._drag is not None:
            self._drag = None
            self.setCursor(Qt.CursorShape.OpenHandCursor if self._hover else Qt.CursorShape.ArrowCursor)
            if self.on_cameo_moved:
                self.on_cameo_moved()
            self.update()
        if self._vdrag is not None:
            self._vdrag = None
            self.setCursor(Qt.CursorShape.OpenHandCursor if self._hover else Qt.CursorShape.ArrowCursor)
            if self.on_vframe_moved:
                self.on_vframe_moved(True)

    def wheelEvent(self, e):
        if self._cameo_hit(self._to_img(e.position())) and self.on_cameo_resized:
            steps = e.angleDelta().y() / 120
            self.on_cameo_resized(min(0.9, max(0.12, self.settings.cameo_size * 1.06 ** steps)))
            e.accept()
            return
        super().wheelEvent(e)

    def _diag_image(self, mode: str) -> QImage | None:
        arr = self.diag_bgra
        if arr is None:
            return None
        h, w = arr.shape[:2]
        if mode == "raw":
            buf = arr.copy()
            buf[..., 3] = 255   # Format_RGB32 requires opaque 0xFF in byte 3
            return QImage(buf.data, w, h, 4 * w, QImage.Format.Format_RGB32).copy()
        if mode == "matte":
            a = arr[..., 3]
            buf = np.empty((h, w, 4), np.uint8)
            buf[..., 0] = a
            buf[..., 1] = a
            buf[..., 2] = a
            buf[..., 3] = 255
            return QImage(buf.data, w, h, 4 * w, QImage.Format.Format_RGB32).copy()
        if mode == "edge":
            # Rubylith diagnostic: crimson tint over keyed-out background so hair/headset bleed pops out
            a = arr[..., 3:4].astype(np.float32) / 255.0
            bg_mask = 1.0 - a
            bgr = arr[..., :3].astype(np.float32)
            out = np.empty((h, w, 4), np.uint8)
            out[..., 0] = np.clip(bgr[..., 0] * (1.0 - 0.58 * bg_mask[..., 0]) + 42 * bg_mask[..., 0], 0, 255)
            out[..., 1] = np.clip(bgr[..., 1] * (1.0 - 0.78 * bg_mask[..., 0]) + 14 * bg_mask[..., 0], 0, 255)
            out[..., 2] = np.clip(bgr[..., 2] * (1.0 - 0.25 * bg_mask[..., 0]) + 220 * bg_mask[..., 0], 0, 255)
            out[..., 3] = 255
            return QImage(out.data, w, h, 4 * w, QImage.Format.Format_RGB32).copy()
        return None

    def _draw_badge(self, p: QPainter, x: float, y: float, text: str, bg=QColor(12, 14, 20, 195),
                    fg=QColor("#f0f2f8")):
        p.save()
        f = QFont("Noto Sans")
        f.setPixelSize(10)
        f.setWeight(QFont.Weight.Bold)
        p.setFont(f)
        tw = p.fontMetrics().horizontalAdvance(text) + 14
        rect = QRectF(x, y, tw, 20)
        p.setPen(QPen(QColor(255, 255, 255, 38), 1))
        p.setBrush(bg)
        p.drawRoundedRect(rect, 5, 5)
        p.setPen(fg)
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
        p.restore()

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#07080b"))
        if self.img is None:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(QColor(TEXT_MUTED))
            f = QFont("Noto Sans")
            f.setPixelSize(13)
            p.setFont(f)
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.message)
            return

        sz = self.img.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        r = QRect((self.width() - sz.width()) // 2, (self.height() - sz.height()) // 2, sz.width(), sz.height())
        self._r = r
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        if self.preview_mode == "matte":
            mimg = self._diag_image("matte")
            p.drawImage(r, mimg if mimg is not None else self.img)
            self._draw_badge(p, r.x() + 10, r.y() + 10, "ALPHA MATTE (PREVIEW ONLY)",
                             QColor(18, 20, 28, 210), QColor("#e2e8f0"))
        elif self.preview_mode == "edge":
            eimg = self._diag_image("edge")
            p.drawImage(r, eimg if eimg is not None else self.img)
            self._draw_badge(p, r.x() + 10, r.y() + 10, "EDGE CHECK · RUBYLITH (PREVIEW ONLY)",
                             QColor(160, 24, 44, 210), QColor("#ffffff"))
        elif self.preview_mode == "split":
            if self.alpha:
                p.drawTiledPixmap(r, self._checker)
            p.drawImage(r, self.img)
            raw = self._diag_image("raw")
            sx = int(round(r.x() + self.split_x * r.width()))
            if raw is not None:
                p.save()
                p.setClipRect(QRect(r.x(), r.y(), max(0, sx - r.x()), r.height()))
                p.drawImage(r, raw)
                p.restore()
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(QPen(QColor("#ffffff"), 2))
            p.drawLine(sx, r.y(), sx, r.bottom())
            # Draggable center grab handle
            hy = r.y() + r.height() // 2
            p.setBrush(QColor(ACCENT))
            p.setPen(QPen(QColor("#ffffff"), 2))
            p.drawEllipse(QPointF(sx, hy), 11, 11)
            p.setPen(QPen(QColor("#ffffff"), 1.5))
            p.drawLine(sx - 4, hy, sx - 2, hy - 3)
            p.drawLine(sx - 4, hy, sx - 2, hy + 3)
            p.drawLine(sx + 4, hy, sx + 2, hy - 3)
            p.drawLine(sx + 4, hy, sx + 2, hy + 3)
            self._draw_badge(p, r.x() + 10, r.y() + 10, "BEFORE · RAW")
            self._draw_badge(p, r.right() - 118, r.y() + 10, "AFTER · STUDIO",
                             QColor(230, 41, 66, 200), QColor("#ffffff"))
        else:
            if self.alpha:
                p.drawTiledPixmap(r, self._checker)
            p.drawImage(r, self.img)

        if self.show_grid:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(QPen(QColor(255, 255, 255, 68), 1, Qt.PenStyle.DashLine))
            for i in (1, 2):
                xx = r.x() + r.width() * i / 3.0
                yy = r.y() + r.height() * i / 3.0
                p.drawLine(QPointF(xx, r.y()), QPointF(xx, r.bottom()))
                p.drawLine(QPointF(r.x(), yy), QPointF(r.right(), yy))
            cx, cy = r.x() + r.width() / 2.0, r.y() + r.height() / 2.0
            p.setPen(QPen(QColor(230, 41, 66, 140), 1))
            p.drawLine(QPointF(cx - 10, cy), QPointF(cx + 10, cy))
            p.drawLine(QPointF(cx, cy - 10), QPointF(cx, cy + 10))

        s = self.settings
        if s is not None and s.layout == "cameo" and not self._draw_tool() and (self._hover or self._drag is not None):
            k = r.width() / self.img.width()
            cx, cy, D = cameo_center(s, self.img.height(), self.img.width())
            box = QRectF(r.x() + (cx - D / 2) * k, r.y() + (cy - D / 2) * k, D * k, D * k)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(ACCENT), 2, Qt.PenStyle.DashLine))
            if s.cameo_shape == "circle":
                p.drawEllipse(box)
            else:
                p.drawRect(box)

        vr = self._vrect()
        if vr is not None:
            k = r.width() / self.img.width()
            box = QRectF(r.x() + vr[0] * k, r.y() + vr[1] * k, vr[2] * k, vr[3] * k)
            shade = QColor(0, 0, 0, 95)
            p.fillRect(QRectF(r.x(), r.y(), box.x() - r.x(), r.height()), shade)
            p.fillRect(QRectF(box.right(), r.y(), r.right() + 1 - box.right(), r.height()), shade)
            p.fillRect(QRectF(box.x(), r.y(), box.width(), box.y() - r.y()), shade)
            p.fillRect(QRectF(box.x(), box.bottom(), box.width(), r.bottom() + 1 - box.bottom()), shade)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(ACCENT), 2, Qt.PenStyle.DashLine))
            p.drawRect(box)
            self._draw_badge(p, box.x() + 6, box.y() + 6, "9:16", QColor(230, 41, 66, 210), QColor("#ffffff"))


class VerticalView(QWidget):
    """Live 9:16 crop monitor with social UI safe zones. Drag = pan, scroll = zoom."""

    def __init__(self, preview: PreviewView, vframe: VT.VerticalFrame):
        super().__init__()
        self.preview, self.vframe = preview, vframe
        self.safe = True
        self.on_moved = None
        self.on_zoom = None
        self._drag = None
        self.setMinimumSize(180, 320)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setToolTip("Drag to pan the 9:16 crop · scroll to zoom")

    def _box(self):
        w = min(self.width(), int(self.height() * VT.ASPECT))
        h = int(w / VT.ASPECT)
        return QRect((self.width() - w) // 2, (self.height() - h) // 2, w, h)

    def mousePressEvent(self, e):
        img = self.preview.img
        if e.button() == Qt.MouseButton.LeftButton and img is not None:
            self._drag = (e.position(), self.vframe.x, self.vframe.y)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        img = self.preview.img
        if self._drag is None or img is None:
            return
        W, H = img.width(), img.height()
        _, _, cw, ch = self.vframe.rect(W, H, self.preview.vframe_size)
        k = cw / max(1, self._box().width())
        d = e.position() - self._drag[0]
        self.vframe.x = self._drag[1] - d.x() * k / W
        self.vframe.y = self._drag[2] - d.y() * k / H
        x0, y0, w, h = self.vframe.rect(W, H, self.preview.vframe_size)
        self.vframe.x, self.vframe.y = (x0 + w / 2) / W, (y0 + h / 2) / H
        if self.on_moved:
            self.on_moved(False)

    def mouseReleaseEvent(self, e):
        if self._drag is not None:
            self._drag = None
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            if self.on_moved:
                self.on_moved(True)

    def wheelEvent(self, e):
        if self.on_zoom:
            self.on_zoom(self.vframe.zoom * 1.06 ** (e.angleDelta().y() / 120))
        e.accept()

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#08090d"))
        box = self._box()
        img = self.preview.img
        if img is None:
            p.setPen(QColor(TEXT_MUTED))
            p.drawText(box, Qt.AlignmentFlag.AlignCenter, "9:16 MONITOR")
            p.setPen(QPen(QColor(BORDER), 1.5))
            p.drawRoundedRect(box.adjusted(0, 0, -1, -1), 6, 6)
            return
        x0, y0, w, h = self.vframe.rect(img.width(), img.height(), self.preview.vframe_size)
        if self.preview.alpha:
            p.drawTiledPixmap(box, self.preview._checker)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawImage(box, img, QRect(x0, y0, w, h))
        if self.safe:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            f = QFont("Noto Sans")
            f.setPixelSize(9)
            f.setWeight(QFont.Weight.Bold)
            p.setFont(f)
            zlabels = {"top": "TOP UI", "bottom": "CAPTIONS / CTA", "right": "UI"}
            for name, (fx, fy, fw, fh) in VT.SAFE_ZONES.items():
                z = QRectF(box.x() + fx * box.width(), box.y() + fy * box.height(),
                           fw * box.width(), fh * box.height())
                p.fillRect(z, QColor(230, 41, 66, 46))
                p.setPen(QPen(QColor(255, 255, 255, 95), 1, Qt.PenStyle.DashLine))
                p.drawRect(z)
                p.setPen(QColor(255, 255, 255, 130))
                p.drawText(z, Qt.AlignmentFlag.AlignCenter, zlabels.get(name, ""))
            p.setPen(QPen(QColor(255, 255, 255, 50), 1))
            for i in (1, 2):
                yy = box.y() + box.height() * i / 3
                p.drawLine(QPointF(box.x(), yy), QPointF(box.right(), yy))
        p.setPen(QPen(QColor(ACCENT), 1.8))
        p.drawRect(box.adjusted(0, 0, -1, -1))


class RegionDialog(QDialog):
    """Drag a box over a still of the shared screen; region = (x0, y0, x1, y1) in 0..1."""

    def __init__(self, parent, bgrx: np.ndarray, region=None):
        super().__init__(parent)
        self.setWindowTitle("Crop Screen Share Region")
        h, w = bgrx.shape[:2]
        self.img = QImage(bgrx.data, w, h, 4 * w, QImage.Format.Format_RGB32).copy()
        self.region = tuple(region) if region else None
        self._a = None
        v = QVBoxLayout(self)
        v.setContentsMargins(14, 14, 14, 14)
        v.addWidget(_hint("Drag a box over the area to show behind you. Only the selected region will be displayed."))
        self.canvas = QWidget()
        self.canvas.setMinimumSize(960, 540)
        self.canvas.paintEvent = self._paint
        self.canvas.mousePressEvent = self._press
        self.canvas.mouseMoveEvent = self._move
        self.canvas.mouseReleaseEvent = lambda e: None
        self.canvas.setCursor(Qt.CursorShape.CrossCursor)
        v.addWidget(self.canvas, 1)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self.resize(1100, 700)

    def _rect(self):
        sz = self.img.size().scaled(self.canvas.size(), Qt.AspectRatioMode.KeepAspectRatio)
        return QRect((self.canvas.width() - sz.width()) // 2, (self.canvas.height() - sz.height()) // 2,
                     sz.width(), sz.height())

    def _n(self, pos):
        r = self._rect()
        return (min(max((pos.x() - r.x()) / r.width(), 0.0), 1.0),
                min(max((pos.y() - r.y()) / r.height(), 0.0), 1.0))

    def _press(self, e):
        self._a = self._n(e.position())
        self.region = None

    def _move(self, e):
        if self._a is None:
            return
        b = self._n(e.position())
        x0, x1 = sorted((self._a[0], b[0]))
        y0, y1 = sorted((self._a[1], b[1]))
        self.region = (x0, y0, x1, y1) if (x1 - x0) > 0.02 and (y1 - y0) > 0.02 else None
        self.canvas.update()

    def _paint(self, _):
        p = QPainter(self.canvas)
        p.fillRect(self.canvas.rect(), QColor("#08090d"))
        r = self._rect()
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawImage(r, self.img)
        if self.region:
            x0, y0, x1, y1 = self.region
            box = QRectF(r.x() + x0 * r.width(), r.y() + y0 * r.height(),
                         (x1 - x0) * r.width(), (y1 - y0) * r.height())
            p.fillRect(QRectF(r), QColor(0, 0, 0, 130))
            p.drawImage(box, self.img, QRectF(x0 * self.img.width(), y0 * self.img.height(),
                                             (x1 - x0) * self.img.width(), (y1 - y0) * self.img.height()))
            p.setPen(QPen(QColor(ACCENT), 2))
            p.drawRect(box)


class ShortcutsDialog(QDialog):
    """Quick reference for all broadcast & annotation keyboard shortcuts."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Keyboard Shortcuts — R9700 Broadcast Studio")
        self.setMinimumWidth(520)
        v = QVBoxLayout(self)
        v.setContentsMargins(18, 16, 18, 16)
        v.setSpacing(12)

        title = QLabel("KEYBOARD SHORTCUTS")
        title.setObjectName("cardTitle")
        v.addWidget(title)

        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(7)
        rows = [
            ("F1 – F6", "Recall saved Studio Scene 1–6"),
            ("Ctrl + O", "Add background images or videos"),
            ("Ctrl + B", "Toggle Before / After Split Compare"),
            ("Ctrl + L", "Toggle Lower Third banner"),
            ("Ctrl + P", "Toggle Camera Privacy Hold (BRB Slate)"),
            ("Esc", "Move / Drag Bubble (exit draw tool)"),
            ("P / H", "Pen / Highlighter"),
            ("A / I / R / O", "Arrow / Line / Box / Circle (Shift = constrain)"),
            ("T / N", "Text label / Numbered step badge"),
            ("L / S / M", "Laser pointer / Spotlight / 2.2× Magnifier"),
            ("X", "Eraser"),
            ("Ctrl + Z / Ctrl + Shift + Z", "Undo / Redo drawing (Right-click also undoes)"),
            ("Delete", "Clear all drawings"),
            ("Double-click any slider", "Reset slider to factory default"),
            ("Ctrl + Q", "Quit studio"),
        ]
        for idx, (k, desc) in enumerate(rows):
            kl = QLabel(k)
            kl.setObjectName("valPill")
            kl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            dl = QLabel(desc)
            dl.setStyleSheet(f"color: {TEXT_SECONDARY};")
            grid.addWidget(kl, idx, 0)
            grid.addWidget(dl, idx, 1)
        grid.setColumnStretch(1, 1)
        v.addLayout(grid)

        close_btn = QPushButton("Done")
        close_btn.setObjectName("primary")
        close_btn.clicked.connect(self.accept)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(close_btn)
        v.addLayout(row)


class Bridge(QObject):
    preview = pyqtSignal(QImage, bool)
    diag = pyqtSignal(object)
    status = pyqtSignal(object)
    lock = pyqtSignal(str)
    snapshot = pyqtSignal(object, bool)
    error = pyqtSignal(str, bool)           # (message, is_info)
    uncheck = pyqtSignal(str)
    screen = pyqtSignal(object, str, str)
    screen_ended = pyqtSignal(str)
    source_changed = pyqtSignal(str)


# ---------------------------------------------------------------------------------------------
# Main Commercial Studio Window
# ---------------------------------------------------------------------------------------------
class Main(QMainWindow):
    def __init__(self):
        super().__init__()
        import torch
        self.setWindowTitle("R9700 Broadcast Studio")
        self.setWindowIcon(IC.icon("brand", size=28))
        self.resize(1600, 990)
        self.setAcceptDrops(True)

        self.cfg = self._load_config()
        self.settings = Settings()
        for k, v in self.cfg.get("settings", {}).items():
            if hasattr(self.settings, k):
                setattr(self.settings, k, tuple(v) if k == "bg_color" else v)
        if self.cfg.get("config_version", 1) < 2:
            self.settings.keep_accessories = True
            self.settings.subject_lock = True
            self.cfg["config_version"] = 2

        self.library = B.Library()
        self.n_gpus = torch.cuda.device_count()
        self.gpus = [g for g in (self.cfg.get("gpus") or []) if int(g.split(":")[1]) < self.n_gpus] \
            or [f"cuda:{i}" for i in range(max(1, self.n_gpus))]
        self.preset = PRESET_BY_KEY.get(str(self.cfg.get("preset", "60")), PRESETS[1])
        self.engine = self.cfg.get("engine", self.preset.engine)
        if self.engine not in ENGINES:
            self.engine = self.preset.engine
        self.want = {"pipewire": False, "v4l2": False, "v4l2alpha": False}
        self.provider = None
        self.screen_busy = False
        self.screen_pending = None
        self.ann = AN.Annotator()
        self.uvc_ctrls = {}
        self.uvc_dev = None
        vc = self.cfg.get("vertical", {})
        self.vframe = VT.VerticalFrame(float(vc.get("x", 0.5)), float(vc.get("y", 0.5)),
                                       float(vc.get("zoom", 1.0)))
        self.rec_mode = self.cfg.get("rec_mode", "long") if self.cfg.get("rec_mode") in VT.REC_MODES else "long"
        self.recording = False
        self._rec_start = 0.0
        self.meters = {}
        self._strip_filter = "all"
        self._slider_map: dict[str, ProSlider] = {}
        self._check_map: dict[str, QWidget] = {}
        self.scenes: list[dict] = list(self.cfg.get("scenes") or DEFAULT_SCENES)

        self.bridge = Bridge()
        self.bridge.preview.connect(self._on_preview)
        self.bridge.diag.connect(self._on_diag)
        self.bridge.status.connect(self._on_status_data)
        self.bridge.lock.connect(self._on_lock_status)
        self.bridge.snapshot.connect(self._on_snapshot)
        self.bridge.error.connect(self._on_banner)
        self.bridge.screen.connect(self._on_screen)
        self.bridge.screen_ended.connect(self._on_screen_ended)
        self.bridge.source_changed.connect(self._on_source_reconnected)
        self.bridge.uncheck.connect(lambda n: {"pipewire": self.pw_btn, "v4l2": self.v4_btn,
                                               "v4l2alpha": self.v4a_btn}[n].setChecked(False))

        self.pipe = LivePipeline(None, on_preview=self._emit_preview, on_status=self._emit_status,
                                 on_error=lambda m: self.bridge.error.emit(m, False),
                                 on_diag=self._emit_diag,
                                 on_source_change=self.bridge.source_changed.emit)

        # ---- Root Layout ------------------------------------------------------------------------
        root = QWidget()
        root.setObjectName("studioRoot")
        root.setAutoFillBackground(True)
        root_v = QVBoxLayout(root)
        root_v.setContentsMargins(10, 10, 10, 10)
        root_v.setSpacing(8)

        root_v.addWidget(self._build_topbar())

        body = QHBoxLayout()
        body.setSpacing(8)

        # Left stage: canvas toolbar + monitor viewport + telemetry + backgrounds & scenes dock
        stage = QVBoxLayout()
        stage.setSpacing(7)
        stage.addWidget(self._build_drawbar())

        vp_frame = QFrame()
        vp_frame.setObjectName("viewportFrame")
        vp_l = QVBoxLayout(vp_frame)
        vp_l.setContentsMargins(2, 2, 2, 2)
        self.view = PreviewView()
        self.view.settings = self.settings
        self.view.ann = self.ann
        self.view.on_cameo_moved = self.changed
        self.view.on_cameo_resized = lambda x: self.cameo_size_slider.set_value(x)
        vp_l.addWidget(self.view)
        stage.addWidget(vp_frame, 1)

        stage.addWidget(self._build_telemetry_bar())

        self.errlabel = QLabel("")
        self.errlabel.setObjectName("errorBanner")
        self.errlabel.setWordWrap(True)
        self.errlabel.hide()
        stage.addWidget(self.errlabel)

        stage.addWidget(self._build_strip())
        body.addLayout(stage, 1)

        # Optional Vertical 9:16 Drawer
        self.vpanel = self._build_vertical_panel()
        body.addWidget(self.vpanel)

        # Right Studio Inspector
        inspector = QFrame()
        inspector.setObjectName("inspectorPane")
        inspector.setFixedWidth(448)
        ins_l = QVBoxLayout(inspector)
        ins_l.setContentsMargins(0, 0, 0, 0)
        ins_l.setSpacing(0)

        tabs = QTabWidget()
        tabs.setDocumentMode(True)
        tabs.addTab(self._scroll(self._build_bg_tab()), "Background")
        tabs.addTab(self._scroll(self._build_layout_tab()), "Layout")
        tabs.addTab(self._scroll(self._build_subject_tab()), "Subject")
        tabs.addTab(self._scroll(self._build_fun_tab()), "Fun")
        tabs.addTab(self._scroll(self._build_camera_tab()), "Camera")
        self._audio_tab = self._scroll(self._build_audio_tab())
        tabs.addTab(self._audio_tab, "Audio")
        self._out_tab = self._scroll(self._build_output_tab())
        tabs.addTab(self._out_tab, "Output")
        self.tabs = tabs
        tabs.currentChanged.connect(lambda _: self._update_meters())
        ins_l.addWidget(tabs)
        body.addWidget(inspector)

        root_v.addLayout(body, 1)
        self.setCentralWidget(root)
        self.setStyleSheet(STYLE)

        # Timers
        self.meter_timer = QTimer(self, interval=40, timeout=self._tick_meters)
        self.rec_timer = QTimer(self, interval=250, timeout=self._tick_rec_timer)
        self.ann_timer = QTimer(self, interval=16, timeout=self.ann.tick)
        self.ann_timer.start()
        self.save_timer = QTimer(self, singleShot=True, timeout=self._save_config)

        # Keyboard Shortcuts
        for seq, fn in (("Ctrl+Q", self.close), ("Ctrl+O", self.add_backgrounds),
                        ("Ctrl+Z", self.ann.undo), ("Ctrl+Shift+Z", self.ann.redo), ("Ctrl+Y", self.ann.redo),
                        ("Delete", self.ann.clear),
                        ("Ctrl+B", self._toggle_split_shortcut),
                        ("Ctrl+L", lambda: self.lt_toggle.setChecked(not self.lt_toggle.isChecked())),
                        ("Ctrl+P", self._toggle_hold_quick)):
            a = QAction(self)
            a.setShortcut(seq)
            a.triggered.connect(fn)
            self.addAction(a)
        for key, tool in AN.SHORTCUTS.items():
            sc_ = QShortcut(QKeySequence(key), self)
            sc_.activated.connect(lambda t=tool: self._set_tool(t))
        for idx in range(6):
            sc_ = QShortcut(QKeySequence(f"F{idx + 1}"), self)
            sc_.activated.connect(lambda i=idx: self._recall_scene_index(i))

        # Startup initialization
        self._apply_engine()
        self._apply_source()
        bg = self.cfg.get("background")
        if bg == "screen":
            if self.settings.mode == "replace":
                self._start_screen(self.cfg.get("screen_kind", "monitor"))
        elif bg and os.path.exists(bg):
            self._set_background(bg, switch_mode=False)
        self._select_mode_tile(self.settings.mode)
        self._show_vertical(bool(self.cfg.get("vertical_panel", False)), save=False)
        if self.cfg.get("mic_on") and self.mic_btn.isEnabled():
            self.mic_btn.setChecked(True)
        else:
            self._toggle_mic(False)
        self._sync_privacy_ui()
        self._sync_lt_quick_btn()

    def _on_preview(self, img, a):
        self.view.set_frame(img, a)
        if self.vpanel.isVisible():
            self.vview.update()

    def _on_diag(self, bgra):
        self.view.set_diag(bgra)

    # ---- config ---------------------------------------------------------------------------------
    def _load_config(self):
        try:
            with open(CONFIG) as f:
                return json.load(f)
        except Exception:  # noqa: BLE001
            return {}

    def _save_config(self):
        os.makedirs(os.path.dirname(CONFIG), exist_ok=True)
        self.cfg.update(settings={k: v for k, v in asdict(self.settings).items() if k != "extra"},
                        engine=self.engine, gpus=self.gpus, preset=self.preset.key,
                        scenes=self.scenes)
        with open(CONFIG, "w") as f:
            json.dump(self.cfg, f, indent=2)

    def changed(self):
        self.save_timer.start(800)

    def _cfg_set(self, key, value):
        self.cfg[key] = value
        if hasattr(self, "save_timer"):
            self.save_timer.start(500)

    # ---- pipeline callbacks (other threads -> Qt signals) ---------------------------------------
    def _emit_preview(self, bgra: np.ndarray, has_alpha: bool):
        h, w = bgra.shape[:2]
        fmt = QImage.Format.Format_ARGB32 if has_alpha else QImage.Format.Format_RGB32
        self.bridge.preview.emit(QImage(bgra.data, w, h, 4 * w, fmt).copy(), has_alpha)

    def _emit_diag(self, bgra: np.ndarray):
        self.bridge.diag.emit(bgra)

    def _emit_status(self, p: LivePipeline):
        st, src = p.stats, p.source
        data = {
            "fps_in": st.fps_in,
            "fps_out": st.fps_out,
            "latency_ms": st.latency_ms,
            "dropped": st.dropped,
            "engine": p.studio.engine_kind if p.studio else "loading…",
            "src": f"{src.width}×{src.height}@{src.fps:g}" if src else "no source",
            "outputs": list(p.outputs.keys()),
            "plate": "ready" if (p.studio and p.studio.plate.ready)
                     else ("capturing" if (p.studio and p.studio.capturing_plate) else "off"),
        }
        self.bridge.status.emit(data)
        if p.studio is not None:
            self.bridge.lock.emit(p.studio.subject_status())

    def _on_status_data(self, d: dict):
        fps_tone = "green" if d["fps_out"] >= max(24.0, self.preset.fps * 0.90) else "amber"
        self.pill_fps.set_state(f"{d['fps_out']:4.1f} / {d['fps_in']:4.1f} FPS", fps_tone)
        lat = d["latency_ms"]
        self.pill_lat.set_state(f"{lat:4.1f} ms", "green" if lat < 25 else ("amber" if lat < 55 else "red"), dot=False)
        self.pill_src.set_state(f"{d['src']}  ·  {d['engine']}", "neutral", dot=False)

        if d["plate"] == "ready":
            self.pill_plate.set_state("PLATE ACTIVE", "green")
            self.pill_plate.show()
            if hasattr(self, "plate_badge"):
                self.plate_badge.set_state("Active ✓", "green")
                self.plate_btn.setText("Re-capture plate (5 s)")
        elif d["plate"] == "capturing":
            self.pill_plate.set_state("CAPTURING PLATE…", "amber")
            self.pill_plate.show()
            if hasattr(self, "plate_badge"):
                self.plate_badge.set_state("Capturing…", "amber")
        else:
            self.pill_plate.hide()
            if hasattr(self, "plate_badge"):
                self.plate_badge.set_state("Not set", "neutral", dot=False)

        outs = d["outputs"]
        if outs:
            names = [{"pipewire": "PW", "v4l2": "V4L2", "v4l2alpha": "V4L2-A",
                      "record": "REC", "record_v": "REC 9:16"}.get(k, k) for k in outs]
            self.pill_out.set_state("ON AIR · " + " · ".join(names), "red")
            self.pill_out.show()
        else:
            self.pill_out.hide()

        if d["dropped"]:
            self.pill_drop.set_state(f"DROP {d['dropped']}", "amber", dot=False)
            self.pill_drop.show()
        else:
            self.pill_drop.hide()

    def _on_lock_status(self, s: str):
        mapping = {
            "locked": ("Subject Locked", "green"),
            "locking on": ("Locking on…", "amber"),
            "looking for subject": ("No Subject", "amber"),
            "starting": ("Starting Tracker…", "blue"),
            "off": ("Lock Off", "neutral"),
            "unavailable": ("No MatAnyone 2", "neutral"),
        }
        txt, tone = mapping.get(s, (s, "amber"))
        self.pill_lock.set_state(txt, tone)
        if hasattr(self, "lock_pill_card"):
            self.lock_pill_card.set_state(txt, tone)

    def _on_banner(self, msg: str, is_info: bool = False):
        if not msg:
            self.errlabel.hide()
            return
        self.errlabel.setObjectName("infoBanner" if is_info else "errorBanner")
        self.errlabel.style().unpolish(self.errlabel)
        self.errlabel.style().polish(self.errlabel)
        self.errlabel.setText(msg)
        self.errlabel.show()
        if not is_info and self.view.img is None:
            self.view.message = msg
            self.view.update()
        QTimer.singleShot(8000, lambda: self.errlabel.hide() if self.errlabel.text() == msg else None)

    def _on_error(self, s: str):
        self._on_banner(s, is_info=False)

    def _on_info(self, s: str):
        self._on_banner(s, is_info=True)

    # ---- layout helpers -------------------------------------------------------------------------
    @staticmethod
    def _scroll(w: QWidget) -> QScrollArea:
        sa = QScrollArea()
        sa.setWidget(w)
        sa.setWidgetResizable(True)
        sa.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        return sa

    def _slider(self, layout, label: str, attr: str | None, lo: float, hi: float, step: float,
                fmt: str = "{:.2f}", on_change=None, value=None) -> ProSlider:
        val = getattr(self.settings, attr) if attr else value
        default = getattr(Settings(), attr) if attr and hasattr(Settings(), attr) else val

        def _cb(x):
            if attr:
                setattr(self.settings, attr, x)
            if on_change:
                on_change(x)
            self.changed()

        ps = ProSlider(label, lo, hi, step, val, default=default, fmt=fmt, on_change=_cb)
        if isinstance(layout, QFormLayout):
            layout.addRow(ps)
        else:
            layout.addWidget(ps)
        if attr:
            self._slider_map[attr] = ps
        return ps

    def _toggle(self, layout, text: str, attr: str, on_change=None, active_color: str = ACCENT) -> ToggleSwitch:
        sw = ToggleSwitch(text, bool(getattr(self.settings, attr)), active_color=active_color)

        def _cb(v):
            setattr(self.settings, attr, bool(v))
            if on_change:
                on_change(bool(v))
            self.changed()

        sw.toggled.connect(_cb)
        layout.addWidget(sw)
        self._check_map[attr] = sw
        return sw

    def _check(self, layout, text: str, attr: str, on_change=None) -> QCheckBox:
        c = QCheckBox(text)
        c.setChecked(bool(getattr(self.settings, attr)))

        def _cb(v):
            setattr(self.settings, attr, bool(v))
            if on_change:
                on_change(bool(v))
            self.changed()

        c.toggled.connect(_cb)
        layout.addWidget(c)
        self._check_map[attr] = c
        return c

    # ---- top broadcast header bar ---------------------------------------------------------------
    def _build_topbar(self):
        bar = QFrame()
        bar.setObjectName("topbar")
        h = QHBoxLayout(bar)
        h.setContentsMargins(12, 8, 12, 8)
        h.setSpacing(8)

        # Brand identity
        logo = QLabel()
        logo.setPixmap(IC.icon("brand", size=28).pixmap(28, 28))
        h.addWidget(logo)
        brand_col = QVBoxLayout()
        brand_col.setContentsMargins(0, 0, 4, 0)
        brand_col.setSpacing(0)
        bt = QLabel("R9700")
        bt.setObjectName("brandTitle")
        bs = QLabel("STUDIO PRO")
        bs.setObjectName("brandSub")
        brand_col.addWidget(bt)
        brand_col.addWidget(bs)
        h.addLayout(brand_col)
        h.addWidget(_vdivider())

        # Source controls
        self.preset_combo = QComboBox()
        self.preset_combo.setMinimumWidth(158)
        for p in PRESETS:
            self.preset_combo.addItem(p.label, p.key)
            self.preset_combo.setItemData(self.preset_combo.count() - 1, p.note, Qt.ItemDataRole.ToolTipRole)
        self.preset_combo.setCurrentIndex(self.preset_combo.findData(self.preset.key))
        self.preset_combo.activated.connect(self._on_preset)
        h.addWidget(self.preset_combo)

        self.cam_combo = QComboBox()
        self.cam_combo.setMinimumWidth(185)
        self.cam_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cam_combo.setMinimumContentsLength(14)
        self._refresh_cameras()
        self.cam_combo.activated.connect(self._on_camera)
        h.addWidget(self.cam_combo, 1)

        cam_refresh = QPushButton("")
        cam_refresh.setObjectName("toolBtn")
        cam_refresh.setIcon(IC.icon("refresh", "#c4cbe0", 15))
        cam_refresh.setToolTip("Rescan webcams and reconnect")
        cam_refresh.clicked.connect(self._on_refresh_cameras)
        h.addWidget(cam_refresh)

        self.engine_combo = QComboBox()
        self.engine_combo.setMinimumWidth(190)
        self.engine_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.engine_combo.setMinimumContentsLength(14)
        for k, lab in ENGINES.items():
            self.engine_combo.addItem(lab, k)
        self.engine_combo.setCurrentIndex(max(0, self.engine_combo.findData(self.engine)))
        self.engine_combo.activated.connect(self._on_engine)
        h.addWidget(self.engine_combo)

        h.addWidget(_vdivider())

        # Broadcast Output Dock
        self.pw_btn = QPushButton("PipeWire")
        self.pw_btn.setObjectName("live")
        self.pw_btn.setIcon(IC.icon("broadcast", "#d8dde8", 16))
        self.pw_btn.setCheckable(True)
        self.pw_btn.setToolTip("Native PipeWire camera (up to 120 fps, carries RGBA alpha for OBS Studio).\n"
                               "OBS: Sources → Video Capture Device (PipeWire) → R9700 Broadcast Camera")
        self.pw_btn.toggled.connect(lambda on: self._set_output("pipewire", on))
        h.addWidget(self.pw_btn)

        self.v4_btn = QPushButton("V4L2")
        self.v4_btn.setObjectName("live")
        self.v4_btn.setIcon(IC.icon("camera", "#d8dde8", 16))
        self.v4_btn.setCheckable(True)
        self.v4_btn.setToolTip("Classic /dev/video42 virtual camera for Zoom, Discord, Teams")
        self.v4_btn.toggled.connect(lambda on: self._set_output("v4l2", on))
        h.addWidget(self.v4_btn)

        self.rec_btn = QPushButton(self._rec_label())
        self.rec_btn.setObjectName("recBtn")
        self.rec_btn.setIcon(IC.icon("rec_dot", "#ff4d63", 14))
        self.rec_btn.setCheckable(True)
        self.rec_btn.toggled.connect(self._toggle_record)
        h.addWidget(self.rec_btn)

        self.rec_timer_lbl = QLabel("00:00")
        self.rec_timer_lbl.setObjectName("recTimer")
        self.rec_timer_lbl.hide()
        h.addWidget(self.rec_timer_lbl)

        mm = QWidget()
        ml = QVBoxLayout(mm)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.setSpacing(2)
        self.mini_mic, self.mini_desk = LevelBar(5, False), LevelBar(5, False)
        ml.addWidget(self.mini_mic)
        ml.addWidget(self.mini_desk)
        mm.setFixedWidth(52)
        mm.setToolTip("Live recording audio: top = mic, bottom = desktop")
        mm.hide()
        self.mini_meters = mm
        h.addWidget(mm)

        h.addWidget(_vdivider())

        # Quick Utility Controls
        self.hold_btn = QPushButton("Hold")
        self.hold_btn.setObjectName("holdBtn")
        self.hold_btn.setIcon(IC.icon("hold", "#d8dde8", 15))
        self.hold_btn.setCheckable(True)
        self.hold_btn.setToolTip("Privacy Hold (Ctrl+P): click to toggle BRB Slate, or right-click for Freeze Frame")
        self.hold_btn.clicked.connect(self._toggle_hold_quick)
        self.hold_btn.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.hold_btn.customContextMenuRequested.connect(self._hold_menu)
        h.addWidget(self.hold_btn)

        self.vert_btn = QPushButton("9:16")
        self.vert_btn.setIcon(IC.icon("vertical", "#d8dde8", 15))
        self.vert_btn.setCheckable(True)
        self.vert_btn.setToolTip("Show/hide Vertical 9:16 Shorts / Reels / TikTok monitor & recorder")
        self.vert_btn.toggled.connect(self._show_vertical)
        h.addWidget(self.vert_btn)

        self.snap_btn = QPushButton("Snapshot")
        self.snap_btn.setIcon(IC.icon("snapshot", "#d8dde8", 15))
        self.snap_btn.setToolTip("Capture full-resolution snapshot & open YouTube/Twitch Thumbnail Maker")
        self.snap_btn.clicked.connect(self._snapshot)
        h.addWidget(self.snap_btn)

        help_btn = QPushButton("")
        help_btn.setObjectName("ghost")
        help_btn.setIcon(IC.icon("help", "#9aa3ba", 17))
        help_btn.setFixedSize(30, 30)
        help_btn.setToolTip("Keyboard Shortcuts")
        help_btn.clicked.connect(lambda: ShortcutsDialog(self).exec())
        h.addWidget(help_btn)

        return bar

    # ---- studio canvas toolbar (monitor mode + draw tools) --------------------------------------
    def _build_drawbar(self):
        bar = QFrame()
        bar.setObjectName("drawbar")
        h = QHBoxLayout(bar)
        h.setContentsMargins(10, 5, 10, 5)
        h.setSpacing(4)

        # Monitor view switcher (preview-only; never touches live outputs)
        self._pmode_group = QButtonGroup(self)
        self._pmode_group.setExclusive(True)
        self._pmode_btns = {}
        for key, label, tip in (
            ("program", "Program", "Live broadcast output"),
            ("split", "Split", "Before / After comparison (Ctrl+B) — drag the divider on preview"),
            ("matte", "Matte", "Preview-only alpha matte (does not affect live stream)"),
            ("edge", "Edge", "Preview-only rubylith overlay to inspect hair & headset edges"),
        ):
            b = QPushButton(label)
            b.setObjectName("segBtn")
            b.setCheckable(True)
            b.setChecked(key == "program")
            b.setToolTip(tip)
            b.clicked.connect(lambda _=None, k=key: self._set_preview_mode(k))
            self._pmode_group.addButton(b)
            self._pmode_btns[key] = b
            h.addWidget(b)

        self.grid_btn = QPushButton("")
        self.grid_btn.setObjectName("toolBtn")
        self.grid_btn.setIcon(IC.icon("grid", "#c4cbe0", 16))
        self.grid_btn.setCheckable(True)
        self.grid_btn.setToolTip("Rule-of-Thirds framing guide (preview only)")
        self.grid_btn.toggled.connect(lambda on: (setattr(self.view, "show_grid", on), self.view.update()))
        h.addWidget(self.grid_btn)

        self.lt_quick_btn = QPushButton("")
        self.lt_quick_btn.setObjectName("toolBtn")
        self.lt_quick_btn.setIcon(IC.icon("lower_third", "#c4cbe0", 16))
        self.lt_quick_btn.setCheckable(True)
        self.lt_quick_btn.setToolTip("Toggle Lower Third banner (Ctrl+L) — edit text in Layout tab")
        self.lt_quick_btn.clicked.connect(self._toggle_lt_quick)
        h.addWidget(self.lt_quick_btn)

        h.addWidget(_vdivider())

        # Crisp vector draw tools
        self.tool_group = QButtonGroup(self)
        self.tool_group.setExclusive(True)
        self.tool_btns = {}
        for key, _legacy_label, tip in AN.TOOLS:
            b = QPushButton("")
            b.setObjectName("toolBtn")
            b.setIcon(IC.icon(key, "#dce1ee", 16))
            b.setCheckable(True)
            b.setToolTip(tip)
            b.setChecked(key == "move")
            b.clicked.connect(lambda _=None, k=key: self._set_tool(k))
            self.tool_group.addButton(b)
            self.tool_btns[key] = b
            h.addWidget(b)

        h.addWidget(_vdivider())

        # Color swatches
        self.color_btns = {}
        for col, name in AN.COLORS:
            b = QPushButton("")
            b.setCheckable(True)
            b.setToolTip(f"Ink: {name}")
            b.setFixedSize(18, 18)
            b.setStyleSheet(
                f"QPushButton {{ background: {col}; border: 2px solid #2b3144; border-radius: 9px; padding: 0; }}"
                f"QPushButton:checked {{ border: 2.5px solid #ffffff; }}")
            b.setChecked(col == self.ann.color)
            b.clicked.connect(lambda _=None, c=col: self._set_color(c))
            self.color_btns[col] = b
            h.addWidget(b)

        wcombo = QComboBox()
        wcombo.setMinimumWidth(88)
        for k, v in AN.WIDTHS.items():
            wcombo.addItem(k, v)
        wcombo.setCurrentIndex(1)
        wcombo.setToolTip("Stroke width")
        wcombo.activated.connect(lambda _: setattr(self.ann, "width", wcombo.currentData()))
        h.addWidget(wcombo)

        fcombo = QComboBox()
        fcombo.setMinimumWidth(94)
        for k, v in AN.FADES.items():
            fcombo.addItem(k, v)
        fcombo.setToolTip("Keep drawings, or auto-fade after 3 / 6 / 12 s")
        fcombo.activated.connect(lambda _: setattr(self.ann, "fade", fcombo.currentData()))
        h.addWidget(fcombo)

        snap = QCheckBox("Snap")
        snap.setChecked(True)
        snap.setToolTip("Auto-straighten rough lines, boxes, and circles")
        snap.toggled.connect(lambda v: setattr(self.ann, "snap", bool(v)))
        h.addWidget(snap)

        top = QCheckBox("Over")
        top.setChecked(self.settings.draw_over_me)
        top.setToolTip("Draw over you (unchecked = drawings stay behind you on the background)")
        top.toggled.connect(lambda v: (setattr(self.settings, "draw_over_me", bool(v)), self.changed()))
        h.addWidget(top)

        for icon_name, tip, fn in (("undo", "Undo (Ctrl+Z or Right-click)", self.ann.undo),
                                   ("redo", "Redo (Ctrl+Shift+Z)", self.ann.redo),
                                   ("trash", "Clear all drawings (Delete)", self.ann.clear)):
            b = QPushButton("")
            b.setObjectName("toolBtn")
            b.setIcon(IC.icon(icon_name, "#b8c0d6", 15))
            b.setToolTip(tip)
            b.clicked.connect(fn)
            h.addWidget(b)

        h.addStretch(1)
        return bar

    def _set_preview_mode(self, mode: str):
        self.view.preview_mode = mode
        self.pipe.preview_diag = (mode != "program")
        if mode in self._pmode_btns:
            self._pmode_btns[mode].setChecked(True)
        self.view.update()

    def _toggle_split_shortcut(self):
        self._set_preview_mode("program" if self.view.preview_mode == "split" else "split")

    def _set_tool(self, tool: str):
        if self.view._text_edit is not None and tool != "text":
            self.view._text_edit.deleteLater()
            self.view._text_edit = None
        self.ann.set_tool(tool)
        if tool in self.tool_btns:
            self.tool_btns[tool].setChecked(True)
        self.view.refresh_cursor()

    def _set_color(self, col: str):
        self.ann.color = col
        for c, b in self.color_btns.items():
            b.setChecked(c == col)

    # ---- telemetry footer bar -------------------------------------------------------------------
    def _build_telemetry_bar(self):
        bar = QFrame()
        bar.setObjectName("telemetry")
        h = QHBoxLayout(bar)
        h.setContentsMargins(10, 5, 10, 5)
        h.setSpacing(6)

        self.pill_fps = StatusPill("0.0 FPS", "neutral")
        self.pill_lat = StatusPill("— ms", "neutral", dot=False)
        self.pill_src = StatusPill("Loading engine…", "neutral", dot=False)
        self.pill_lock = StatusPill("Subject Lock", "neutral")
        self.pill_plate = StatusPill("PLATE ACTIVE", "green")
        self.pill_plate.hide()
        self.pill_out = StatusPill("ON AIR", "red")
        self.pill_out.hide()
        self.pill_drop = StatusPill("DROP 0", "amber", dot=False)
        self.pill_drop.hide()

        for w in (self.pill_fps, self.pill_lat, self.pill_src):
            h.addWidget(w)
        h.addStretch(1)
        for w in (self.pill_drop, self.pill_plate, self.pill_lock, self.pill_out):
            h.addWidget(w)
        return bar

    # ---- background & scenes dock ---------------------------------------------------------------
    def _build_strip(self):
        f = QFrame()
        f.setObjectName("strip")
        v = QVBoxLayout(f)
        v.setContentsMargins(10, 8, 10, 8)
        v.setSpacing(6)

        # Row 1: Studio Scenes bar + quick save
        sc_row = QHBoxLayout()
        sc_row.setSpacing(5)
        sl = QLabel("SCENES")
        sl.setObjectName("sectionLabel")
        sc_row.addWidget(sl)
        self._scene_bar = QHBoxLayout()
        self._scene_bar.setSpacing(5)
        sc_row.addLayout(self._scene_bar)
        save_sc = QPushButton("Save Scene")
        save_sc.setObjectName("ghost")
        save_sc.setIcon(IC.icon("plus", "#9aa3ba", 13))
        save_sc.setToolTip("Save current mode, layout, matte, look & lower third as a 1-click Scene (F1–F6)")
        save_sc.clicked.connect(self._save_new_scene)
        sc_row.addWidget(save_sc)
        sc_row.addStretch(1)

        # Strip filter segmented pills
        self._filter_group = QButtonGroup(self)
        self._filter_group.setExclusive(True)
        for fk, flab in (("all", "All"), ("modes", "Modes"), ("user", "Library"), ("builtin", "Built-in")):
            b = QPushButton(flab)
            b.setObjectName("segBtn")
            b.setCheckable(True)
            b.setChecked(fk == "all")
            b.clicked.connect(lambda _=None, k=fk: self._set_strip_filter(k))
            self._filter_group.addButton(b)
            sc_row.addWidget(b)

        add = QPushButton("Add Media…")
        add.setIcon(IC.icon("plus", "#eef0f6", 13))
        add.setToolTip("Add background images, GIFs, or videos (Ctrl+O) · or drag & drop anywhere")
        add.clicked.connect(self.add_backgrounds)
        sc_row.addWidget(add)
        v.addLayout(sc_row)

        self._rebuild_scenes()

        # Row 2: Horizontal media & mode tiles
        self.strip = QListWidget()
        self.strip.setViewMode(QListView.ViewMode.IconMode)
        self.strip.setFlow(QListView.Flow.LeftToRight)
        self.strip.setWrapping(False)
        self.strip.setIconSize(QSize(148, 84))
        self.strip.setGridSize(QSize(164, 118))
        self.strip.setFixedHeight(138)
        self.strip.setMovement(QListView.Movement.Static)
        self.strip.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.strip.customContextMenuRequested.connect(self._strip_menu)
        self.strip.itemClicked.connect(self._on_tile)
        v.addWidget(self.strip)
        self._fill_strip()
        return f

    def _rebuild_scenes(self):
        while self._scene_bar.count():
            it = self._scene_bar.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        for idx, sc in enumerate(self.scenes[:8]):
            hk = f"F{idx + 1} · " if idx < 6 else ""
            b = QPushButton(f"{hk}{sc.get('name', f'Scene {idx + 1}')}")
            b.setObjectName("sceneChip")
            b.setToolTip("Click to recall scene · Right-click to update, rename, or delete")
            b.clicked.connect(lambda _=None, i=idx: self._recall_scene_index(i))
            b.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            b.customContextMenuRequested.connect(lambda pos, i=idx, btn=b: self._scene_menu(btn, pos, i))
            self._scene_bar.addWidget(b)

    def _capture_scene_dict(self, name: str) -> dict:
        d = {"name": name}
        for k in SCENE_KEYS:
            if hasattr(self.settings, k):
                d[k] = getattr(self.settings, k)
        if self.cfg.get("background") and self.cfg.get("background") != "screen":
            d["background"] = self.cfg.get("background")
        return d

    def _save_new_scene(self):
        name, ok = QInputDialog.getText(self, "Save Studio Scene", "Scene name:",
                                        text=f"Scene {len(self.scenes) + 1}")
        if ok and name.strip():
            self.scenes.append(self._capture_scene_dict(name.strip()[:22]))
            self._rebuild_scenes()
            self.changed()
            self._on_info(f"Saved scene “{name.strip()}”.")

    def _scene_menu(self, btn, pos, idx: int):
        m = QMenu(self)
        m.addAction("Update with current settings", lambda: self._update_scene(idx))
        m.addAction("Rename…", lambda: self._rename_scene(idx))
        if len(self.scenes) > 1:
            m.addSeparator()
            m.addAction("Delete scene", lambda: self._delete_scene(idx))
        m.exec(btn.mapToGlobal(pos))

    def _update_scene(self, idx: int):
        if 0 <= idx < len(self.scenes):
            self.scenes[idx] = self._capture_scene_dict(self.scenes[idx]["name"])
            self.changed()
            self._on_info(f"Updated scene “{self.scenes[idx]['name']}”.")

    def _rename_scene(self, idx: int):
        if 0 <= idx < len(self.scenes):
            name, ok = QInputDialog.getText(self, "Rename Scene", "New name:", text=self.scenes[idx]["name"])
            if ok and name.strip():
                self.scenes[idx]["name"] = name.strip()[:22]
                self._rebuild_scenes()
                self.changed()

    def _delete_scene(self, idx: int):
        if 0 <= idx < len(self.scenes):
            self.scenes.pop(idx)
            self._rebuild_scenes()
            self.changed()

    def _recall_scene_index(self, idx: int):
        if not (0 <= idx < len(self.scenes)):
            return
        sc = self.scenes[idx]
        for k, v in sc.items():
            if k in ("name", "background"):
                continue
            if hasattr(self.settings, k):
                setattr(self.settings, k, v)
        bg = sc.get("background")
        if bg and os.path.exists(bg) and self.settings.mode == "replace":
            self._set_background(bg, switch_mode=False)
        self._sync_controls_from_settings()
        self._select_mode_tile(self.settings.mode)
        self.changed()
        self._on_info(f"Scene: {sc.get('name', 'Recalled')}")

    def _sync_controls_from_settings(self):
        """Sync all inspector sliders, toggles, and combos after recalling a scene or look preset."""
        for attr, sl in self._slider_map.items():
            if hasattr(self.settings, attr):
                sl.slider.blockSignals(True)
                sl.set_value(getattr(self.settings, attr))
                sl.val_lab.setText(sl._fmt.format(getattr(self.settings, attr)))
                sl.slider.blockSignals(False)
        for attr, w in self._check_map.items():
            if hasattr(self.settings, attr):
                w.blockSignals(True)
                w.setChecked(bool(getattr(self.settings, attr)))
                w.blockSignals(False)
        if hasattr(self, "layout_combo"):
            self.layout_combo.setCurrentIndex(max(0, self.layout_combo.findData(self.settings.layout)))
        if hasattr(self, "lt_name"):
            self.lt_name.setText(self.settings.lower_third_name)
            self.lt_sub.setText(self.settings.lower_third_sub)
            self.lt_style.setCurrentIndex(max(0, self.lt_style.findData(self.settings.lower_third_style)))
            self.lt_pos.setCurrentIndex(max(0, self.lt_pos.findData(self.settings.lower_third_pos)))
        self._sync_lt_quick_btn()

    def _set_strip_filter(self, flt: str):
        self._strip_filter = flt
        self._fill_strip()
        self._select_mode_tile(self.settings.mode)

    def _fill_strip(self):
        self.strip.clear()
        self._tile_by_path = {}
        flt = self._strip_filter
        if flt in ("all", "modes"):
            for kind, label, tip in SPECIAL_TILES:
                it = QListWidgetItem(_icon(IC.tile_pixmap(kind, color=self.settings.bg_color)), label)
                it.setData(Qt.ItemDataRole.UserRole, ("mode", kind))
                it.setToolTip(tip)
                self.strip.addItem(it)
        if flt in ("all", "user", "builtin"):
            for path, builtin in self.library.items():
                if flt == "user" and builtin:
                    continue
                if flt == "builtin" and not builtin:
                    continue
                name = os.path.splitext(os.path.basename(path))[0]
                if builtin and name[:2].isdigit():
                    name = name[3:]
                it = QListWidgetItem(_icon(IC.tile_pixmap("off")),
                                     ("▶ " if B.kind_of(path) == "video" else "") + name)
                it.setData(Qt.ItemDataRole.UserRole, ("bg", path, builtin))
                it.setToolTip(path)
                self.strip.addItem(it)
                self._tile_by_path[path] = it
                job = _ThumbJob(path)
                job.sig.done.connect(self._on_thumb)
                QThreadPool.globalInstance().start(job)

    def _on_thumb(self, path, img):
        it = self._tile_by_path.get(path)
        if it is not None:
            it.setIcon(_icon(QPixmap.fromImage(img)))

    def _on_tile(self, it):
        d = it.data(Qt.ItemDataRole.UserRole)
        if d in (("mode", "screen"), ("mode", "window")):
            kind = "window" if d[1] == "window" else "monitor"
            prov = self.provider
            if isinstance(prov, screencap.ScreenBackground) and self.cfg.get("screen_kind") == kind:
                self._set_mode("replace")
            else:
                self._start_screen(kind)
        elif d[0] == "mode":
            self._set_mode(d[1])
            if d[1] == "transparent" and not (self.pw_btn.isChecked() or self.v4a_btn.isChecked()):
                self._on_info("Transparent mode active — enable PipeWire (OBS PipeWire source) or "
                              "V4L2 Alpha (Output tab) to stream real RGBA alpha.")
        else:
            self._set_background(d[1])

    def _strip_menu(self, pos):
        it = self.strip.itemAt(pos)
        if it is None:
            return
        d = it.data(Qt.ItemDataRole.UserRole)
        if d[0] != "bg":
            return
        m = QMenu(self)
        if not d[2]:
            m.addAction("Remove from library", lambda: (self.library.remove(d[1]), self._fill_strip(),
                                                        self._select_mode_tile(self.settings.mode)))
        m.addAction("Show in folder", lambda: _open_folder(os.path.dirname(d[1])))
        m.exec(self.strip.mapToGlobal(pos))

    def _select_mode_tile(self, mode):
        for i in range(self.strip.count()):
            d = self.strip.item(i).data(Qt.ItemDataRole.UserRole)
            bg = self.cfg.get("background")
            if (mode != "replace" and d[0] == "mode" and d[1] == mode) or \
               (mode == "replace" and bg == "screen" and
                d == ("mode", "window" if self.cfg.get("screen_kind") == "window" else "screen")) or \
               (mode == "replace" and d[0] == "bg" and d[1] == bg):
                self.strip.setCurrentRow(i)
                return

    def _set_mode(self, mode):
        self.settings.mode = mode
        self._select_mode_tile(mode)
        self.changed()

    def _set_background(self, path, switch_mode=True):
        try:
            prov = B.BackgroundProvider(path, self.settings.bg_fit)
        except Exception as e:  # noqa: BLE001
            self._on_error(f"Can't use {os.path.basename(path)}: {e}")
            return
        self._use_provider(prov, path, switch_mode)

    def _use_provider(self, prov, key, switch_mode=True):
        old, self.provider = self.provider, prov

        def do(p):
            if p.studio is not None:
                p.studio.compositor.background_src = prov
            if old is not None:
                threading.Thread(target=old.close, name="r9700-bg-close", daemon=True).start()
        self.pipe.command(do)
        self.cfg["background"] = key
        if switch_mode:
            self.settings.mode = "replace"
        self._select_mode_tile(self.settings.mode)
        self._sync_screen_ui()
        self.changed()

    # ---- source / engine / outputs --------------------------------------------------------------
    def _refresh_cameras(self):
        from .media import list_cameras
        cur = self.cfg.get("source")
        self.cam_combo.clear()
        for dev, label in list_cameras():
            self.cam_combo.addItem(label, dev)
        for f in self.cfg.get("recent_files", [])[-5:]:
            if os.path.exists(f):
                self.cam_combo.addItem("File: " + os.path.basename(f), f)
        self.cam_combo.addItem("Open video file as camera…", "__open__")
        i = self.cam_combo.findData(cur)
        self.cam_combo.setCurrentIndex(i if i >= 0 else 0)

    def _on_refresh_cameras(self):
        self._refresh_cameras()
        self._apply_source()

    def _on_source_reconnected(self, new_uri: str):
        self.cfg["source"] = new_uri
        self._refresh_cameras()
        pr = self.preset
        plate_path = _plate_cache_path(new_uri, pr.width, pr.height)
        self.pipe.command(lambda p: p.studio and p.studio.load_plate(plate_path))
        self.pipe.command(self._sync_outputs)
        self._load_uvc(new_uri)
        self._on_info(f"Camera reconnected ({new_uri})")
        self.changed()

    def _on_camera(self, _):
        if self.cam_combo.currentData() == "__open__":
            p, _ = QFileDialog.getOpenFileName(self, "Use a video file as the camera",
                                               os.path.expanduser("~/Videos"), B.FILE_FILTER)
            if not p:
                self.cam_combo.setCurrentIndex(0)
                return
            self.cfg["recent_files"] = ([f for f in self.cfg.get("recent_files", []) if f != p] + [p])[-5:]
            self.cfg["source"] = p
            self._refresh_cameras()
        self._apply_source()

    def _on_preset(self, _):
        self.preset = PRESET_BY_KEY[self.preset_combo.currentData()]
        self.engine = self.preset.engine
        self.engine_combo.setCurrentIndex(self.engine_combo.findData(self.engine))
        self._apply_engine()
        self._apply_source()
        if self.exposure_lock.isChecked():
            self._lock_exposure(True)
        self.changed()

    def _on_engine(self, _):
        self.engine = self.engine_combo.currentData()
        self._apply_engine()
        self.changed()

    def _apply_engine(self):
        kind, gpus, settings = self.engine, list(self.gpus), self.settings
        if hasattr(self, "pill_src"):
            self.pill_src.set_state(f"Loading {kind}…", "blue")

        def do(p):
            from .studio import Studio
            if p.studio is None:
                p.studio = Studio(kind, gpus, settings)
            else:
                old = p.studio.engine
                p.studio.set_engine(kind, gpus)
                if old is not p.studio.engine and hasattr(old, "close"):
                    old.close()
            if self.provider is not None:
                p.studio.compositor.background_src = self.provider
            p.studio.compositor.annotations = self.ann
        self.pipe.command(do)

    def _apply_source(self):
        uri = self.cam_combo.currentData()
        if uri == "__open__":
            uri = None
        self.cfg["source"] = uri
        pr = self.preset
        self.pipe.set_source(uri, pr.width, pr.height, pr.fps)
        # Auto-reload saved clean plate for this camera & resolution if present
        plate_path = _plate_cache_path(uri, pr.width, pr.height)
        self.pipe.command(lambda p: p.studio and p.studio.load_plate(plate_path))
        self.pipe.command(self._sync_outputs)
        self._load_uvc(uri)
        self.changed()
        if not uri:
            self.view.img = None
            self.view.message = "No camera detected — plug in a webcam or choose “Open video file as camera…”"
            self.view.update()

    def _set_output(self, name, on):
        self.want[name] = on
        self.pipe.command(self._sync_outputs)

    def _sync_outputs(self, p: LivePipeline):
        if p.source is None:
            return
        w, h, fps = p.source.width, p.source.height, max(1, int(round(p.source.fps)))
        for name, on in self.want.items():
            cur = p.outputs.get(name)
            ok = cur is not None and getattr(cur, "size", None) == (w, h) and getattr(cur, "fps", None) == fps
            if on and not ok:
                try:
                    if name == "pipewire":
                        from .pwcam import PipeWireCamera
                        sink = PipeWireCamera(w, h, fps)
                    else:
                        from .v4l2out import V4L2Camera
                        sink = V4L2Camera(w, h, fps, "ABGR32" if name == "v4l2alpha" else "YUYV")
                    p._swap_output(name, sink)
                except Exception as e:  # noqa: BLE001
                    self.want[name] = False
                    self.bridge.error.emit(str(e), False)
                    self.bridge.uncheck.emit(name)
            elif not on and cur is not None:
                p._swap_output(name, None)

    def _rec_label(self):
        return {"long": "Rec", "vertical": "Rec 9:16", "both": "Rec ×2"}[self.rec_mode]

    def _tick_rec_timer(self):
        if not self.recording:
            return
        secs = int(time.monotonic() - self._rec_start)
        hh, rem = divmod(secs, 3600)
        mm, ss = divmod(rem, 60)
        self.rec_timer_lbl.setText(f"{hh:02d}:{mm:02d}:{ss:02d}" if hh else f"{mm:02d}:{ss:02d}")

    def _toggle_record(self, on):
        self.recording = on
        if on:
            self._rec_start = time.monotonic()
            self.rec_timer_lbl.setText("00:00")
            self.rec_timer_lbl.show()
            self.rec_timer.start()
            codec = self.codec_combo.currentData()
            audio_choice = self.audio_combo.currentData()
            desk_choice = self.desk_combo.currentData()
            audio_adj = float(self.audio_sync.value())
            mode = self.rec_mode
            name = self.take_name.text()
            vsize_key = self.vsize_combo.currentData()
            vframe = self.vframe
            if mode != "long" and self.view.img is not None:
                self.view.vframe_size = vframe.size(self.view.img.width(), self.view.img.height())

            def do(p):
                from .media import Recorder, resolve_audio, resolve_desktop
                if p.source is None:
                    return
                os.makedirs(RECORD_DIR, exist_ok=True)
                ext = "mov" if codec == "prores4444" else "mp4"
                paths = VT.recording_paths(RECORD_DIR, mode, ext, name)
                fps = max(1, int(round(p.source.fps)))
                W, H = p.source.width, p.source.height
                offset = p.stats.latency_ms + 2000 / fps + audio_adj
                audio = resolve_audio(audio_choice)
                desktop = resolve_desktop(desk_choice)
                msgs = []
                for kind, path in paths.items():
                    try:
                        if kind == "vertical":
                            crop_size = vframe.size(W, H)
                            rec = Recorder(path, W, H, fps, codec, alpha=codec == "prores4444", audio=audio,
                                           audio_offset_ms=offset, desktop=desktop, crop=vframe,
                                           out_size=VT.output_size(vsize_key, crop_size))
                            p._swap_output("record_v", rec)
                        else:
                            rec = Recorder(path, W, H, fps, codec, alpha=codec == "prores4444", audio=audio,
                                           audio_offset_ms=offset, desktop=desktop)
                            p._swap_output("record", rec)
                        msgs.append(os.path.basename(path))
                    except Exception as e:  # noqa: BLE001
                        self.bridge.error.emit(f"{kind} recording failed: {e}", False)
                snd = [f"mic ({audio})"] if audio else []
                snd += ["desktop audio"] if desktop else []
                self.bridge.error.emit("Recording " + (" + ".join(snd) if snd else "video only")
                                       + " → " + " + ".join(msgs), True)
            self.pipe.command(do)
        else:
            self.rec_timer.stop()
            self.rec_timer_lbl.hide()
            self.pipe.remove_output("record")
            self.pipe.remove_output("record_v")
            self.view.vframe_size = None
            self._on_info(f"Recording saved to {RECORD_DIR}")
        self._update_meters()
        self.rec_btn.setText("Stop" if on else self._rec_label())
        self.rec_btn.setIcon(IC.icon("stop_sq" if on else "rec_dot", "#ffffff" if on else "#ff4d63", 14))
        for wdg in (self.rec_mode_combo, self.vsize_combo, self.vzoom_slider, self.take_name,
                    self.audio_combo, self.desk_combo):
            wdg.setEnabled(not on)

    # ---- privacy hold & lower third quick controls ----------------------------------------------
    def _toggle_hold_quick(self):
        if self.settings.privacy_mode == "none":
            self.settings.privacy_mode = "slate"
        else:
            self.settings.privacy_mode = "none"
        self._sync_privacy_ui()
        self.changed()

    def _hold_menu(self, pos):
        m = QMenu(self)
        m.addAction("Live Camera (Resume)", lambda: self._set_privacy_mode("none"))
        m.addAction("Freeze Current Frame", lambda: self._set_privacy_mode("freeze"))
        m.addAction("Show BRB Studio Slate", lambda: self._set_privacy_mode("slate"))
        m.exec(self.hold_btn.mapToGlobal(pos))

    def _set_privacy_mode(self, mode: str):
        self.settings.privacy_mode = mode
        self._sync_privacy_ui()
        self.changed()

    def _sync_privacy_ui(self):
        m = self.settings.privacy_mode
        on = m != "none"
        self.hold_btn.blockSignals(True)
        self.hold_btn.setChecked(on)
        self.hold_btn.setText("Frozen" if m == "freeze" else ("BRB Slate" if m == "slate" else "Hold"))
        self.hold_btn.blockSignals(False)
        if hasattr(self, "privacy_combo"):
            self.privacy_combo.blockSignals(True)
            self.privacy_combo.setCurrentIndex(max(0, self.privacy_combo.findData(m)))
            self.privacy_combo.blockSignals(False)

    def _toggle_lt_quick(self):
        on = not self.settings.lower_third_on
        if on and not self.settings.lower_third_name.strip() and not self.settings.lower_third_sub.strip():
            self.settings.lower_third_name = "R9700 Broadcast"
            self.settings.lower_third_sub = "Live Studio"
            if hasattr(self, "lt_name"):
                self.lt_name.setText(self.settings.lower_third_name)
                self.lt_sub.setText(self.settings.lower_third_sub)
        self.settings.lower_third_on = on
        if hasattr(self, "lt_toggle"):
            self.lt_toggle.blockSignals(True)
            self.lt_toggle.setChecked(on)
            self.lt_toggle.blockSignals(False)
        self._sync_lt_quick_btn()
        self.changed()

    def _sync_lt_quick_btn(self):
        if hasattr(self, "lt_quick_btn"):
            self.lt_quick_btn.blockSignals(True)
            self.lt_quick_btn.setChecked(bool(self.settings.lower_third_on))
            self.lt_quick_btn.blockSignals(False)

    # ---- snapshot -------------------------------------------------------------------------------
    def _snapshot(self):
        secs = self.snap_timer.currentData() if hasattr(self, "snap_timer") else 0
        if secs:
            self._snap_left = secs

            def tick():
                if self._snap_left <= 0:
                    self.snap_btn.setText("Snapshot")
                    self.pipe.snap_cb = self.bridge.snapshot.emit
                    return
                self.snap_btn.setText(f"{self._snap_left}s…")
                self._snap_left -= 1
                QTimer.singleShot(1000, tick)
            tick()
        else:
            self.pipe.snap_cb = self.bridge.snapshot.emit

    def _on_snapshot(self, bgra, has_alpha):
        from .thumbnail import ThumbnailDialog, save_snapshot
        path, img = save_snapshot(bgra, has_alpha)
        self._on_info(f"Snapshot saved: {path}")
        dlg = ThumbnailDialog(img, path, self)
        dlg.show()
        self._thumb_dlg = dlg

    # ---- vertical 9:16 drawer -------------------------------------------------------------------
    def _build_vertical_panel(self):
        f = QFrame()
        f.setObjectName("vpanel")
        f.setFixedWidth(292)
        v = QVBoxLayout(f)
        v.setContentsMargins(10, 10, 10, 10)
        v.setSpacing(8)

        head = QHBoxLayout()
        t = QLabel("VERTICAL 9:16")
        t.setObjectName("cardTitle")
        head.addWidget(t, 1)
        close = QPushButton("✕")
        close.setObjectName("ghost")
        close.setFixedSize(26, 26)
        close.setToolTip("Hide vertical monitor (recording mode is kept)")
        close.clicked.connect(lambda: self.vert_btn.setChecked(False))
        head.addWidget(close)
        v.addLayout(head)

        self.vview = VerticalView(self.view, self.vframe)
        self.vview.safe = bool(self.cfg.get("vertical_safe", True))
        self.vview.on_moved = self._on_vframe_moved
        self.vview.on_zoom = lambda z: None if self.recording and self.rec_mode != "long" \
            else self.vzoom_slider.set_value(min(2.5, max(1.0, z)))
        self.view.on_vframe_moved = self._on_vframe_moved
        v.addWidget(self.vview, 1)

        form = QFormLayout()
        form.setSpacing(6)
        self.rec_mode_combo = QComboBox()
        for k, lab in VT.REC_MODES.items():
            self.rec_mode_combo.addItem(lab, k)
        self.rec_mode_combo.setCurrentIndex(self.rec_mode_combo.findData(self.rec_mode))
        self.rec_mode_combo.activated.connect(self._on_rec_mode)
        form.addRow("Record", self.rec_mode_combo)

        self.take_name = QLineEdit(self.cfg.get("take_name", ""))
        self.take_name.setPlaceholderText("date + time")
        self.take_name.editingFinished.connect(lambda: self._cfg_set("take_name", self.take_name.text()))
        form.addRow("Take", self.take_name)

        self.vsize_combo = QComboBox()
        self.vsize_combo.addItem("1080×1920 (Shorts / Reels)", "1080x1920")
        self.vsize_combo.addItem("Native crop", "native")
        self.vsize_combo.setCurrentIndex(max(0, self.vsize_combo.findData(self.cfg.get("vertical_size", "1080x1920"))))
        self.vsize_combo.activated.connect(lambda _: self._cfg_set("vertical_size", self.vsize_combo.currentData()))
        form.addRow("Output", self.vsize_combo)
        v.addLayout(form)

        self.vzoom_slider = self._slider(v, "Crop zoom", None, 1.0, 2.5, 0.05, "{:.2f}×",
                                         on_change=self._on_vzoom, value=self.vframe.zoom)
        row = QHBoxLayout()
        safe = QCheckBox("Safe zones")
        safe.setChecked(self.vview.safe)
        safe.toggled.connect(lambda on: (setattr(self.vview, "safe", on), self.vview.update(),
                                         self._cfg_set("vertical_safe", on)))
        row.addWidget(safe, 1)
        centre = QPushButton("Centre")
        centre.clicked.connect(self._centre_vframe)
        row.addWidget(centre)
        v.addLayout(row)
        v.addWidget(_hint("Drag to pan crop even while recording."))
        return f

    def _show_vertical(self, on, save=True):
        if not save:
            self._vstartup = True
        if self.vert_btn.isChecked() != on:
            self.vert_btn.setChecked(on)
            self._vstartup = False
            return
        self.vpanel.setVisible(on)
        self.view.vframe = self.vframe if on else None
        self.view.update()
        if not getattr(self, "_vstartup", False):
            self._cfg_set("vertical_panel", on)
        if not save:
            self._vstartup = False

    def _on_rec_mode(self, _):
        self.rec_mode = self.rec_mode_combo.currentData()
        self.rec_btn.setText(self._rec_label())
        self._cfg_set("rec_mode", self.rec_mode)

    def _on_vzoom(self, z):
        self.vframe.zoom = z
        self._on_vframe_moved(True)

    def _centre_vframe(self):
        self.vframe.x = self.vframe.y = 0.5
        self._on_vframe_moved(True)

    def _on_vframe_moved(self, save):
        self.view.update()
        self.vview.update()
        if save:
            self._cfg_set("vertical", {"x": round(self.vframe.x, 4), "y": round(self.vframe.y, 4),
                                       "zoom": round(self.vframe.zoom, 3)})

    # ---- screen share ---------------------------------------------------------------------------
    def _start_screen(self, kind="monitor", pick=False):
        if self.screen_busy and self.screen_pending is not None:
            self.screen_pending.cancel()
        backend = screencap.backend_name()
        if backend is None:
            self._on_error(screencap.missing_reason())
            return
        geometry = None
        if backend != "portal":
            scr = QGuiApplication.screens()
            i = min(max(0, self.screen_combo.currentIndex()), len(scr) - 1)
            g, k = scr[i].geometry(), scr[i].devicePixelRatio()
            geometry = (int(g.x() * k), int(g.y() * k), int(g.width() * k), int(g.height() * k))
        token = None if pick else (self.cfg.get("screen_tokens") or {}).get(kind)
        self.screen_busy = True
        what = "window" if kind == "window" else "screen"
        self.screen_status.setText(f"Select a {what} in your desktop dialog…" if backend == "portal"
                                   else "Starting screen capture…")
        gen = self._screen_gen = getattr(self, "_screen_gen", 0) + 1

        def on_session(ps):
            self.screen_pending = ps

        def run():
            try:
                share = screencap.start_share(kind, token, geometry, on_end=self.bridge.screen_ended.emit,
                                              on_session=on_session)
                if gen != self._screen_gen:
                    share.close()
                    return
                self.bridge.screen.emit(share, kind, "")
            except screencap.PortalCancelled:
                if gen == self._screen_gen:
                    self.bridge.screen.emit(None, kind, "")
            except Exception as e:  # noqa: BLE001
                if gen == self._screen_gen:
                    self.bridge.screen.emit(None, kind, str(e))
        threading.Thread(target=run, name="r9700-screen-pick", daemon=True).start()

    def _on_screen_ended(self, msg):
        self._on_error(msg.replace("screen share ended", "Screen share ended (window closed or stopped)")
                       + " — pick it again from the strip.")

    def _on_screen(self, share, kind, err):
        self.screen_busy = False
        self.screen_pending = None
        if share is None:
            if err:
                self._on_error(f"Screen share: {err}")
            self._sync_screen_ui()
            return
        if share.restore_token:
            self.cfg.setdefault("screen_tokens", {})[kind] = share.restore_token
        self.cfg["screen_kind"] = kind
        self._use_provider(screencap.ScreenBackground(share, self.cfg.get("screen_region")), "screen")

    def _stop_screen(self):
        if not isinstance(self.provider, screencap.ScreenBackground):
            return
        fallback = next((p for p, _ in self.library.items()), None)
        if fallback:
            self._set_background(fallback, switch_mode=self.settings.mode == "replace")
        else:
            self._use_provider(None, None, switch_mode=False)
            self._set_mode("blur")

    def _sync_screen_ui(self):
        if not hasattr(self, "screen_status"):
            return
        prov = self.provider
        on = isinstance(prov, screencap.ScreenBackground)
        self.screen_stop.setEnabled(on)
        self.region_btn.setEnabled(on)
        self.region_reset.setEnabled(on and prov.region is not None)
        if on:
            self.screen_pill.set_state("Sharing", "blue")
            self.screen_status.setText(f"{prov.share.label}" + (" · cropped" if prov.region else ""))
        elif not self.screen_busy:
            self.screen_pill.set_state("Idle", "neutral", dot=False)
            self.screen_status.setText("Not sharing")

    def _choose_region(self):
        prov = self.provider
        if not isinstance(prov, screencap.ScreenBackground):
            return
        frame = prov.snapshot()
        if frame is None:
            self._on_error("No frame received from screen share yet.")
            return
        dlg = RegionDialog(self, frame, prov.region)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.region is not None:
            self._set_region(dlg.region)

    def _set_region(self, region):
        self.cfg["screen_region"] = list(region) if region else None
        prov = self.provider
        if isinstance(prov, screencap.ScreenBackground):
            prov.region = tuple(region) if region else None
        self._sync_screen_ui()
        self.changed()

    def add_backgrounds(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Add Backgrounds", os.path.expanduser("~/Pictures"),
                                                B.FILE_FILTER)
        self._import(paths)

    def _import(self, paths):
        if not paths:
            return
        added = self.library.add(paths)
        known = set(self.library.user)
        bad = [os.path.basename(p) for p in paths if os.path.abspath(p) not in known]
        if bad:
            self._on_error("Unsupported format: " + ", ".join(bad))
        if added:
            self._fill_strip()
            self._set_background(added[-1])
        elif paths and not bad:
            self._set_background(os.path.abspath(paths[-1]))

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self._import([u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()])

    # =============================================================================================
    # INSPECTOR TABS
    # =============================================================================================
    def _tab_container(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(10, 10, 10, 12)
        v.setSpacing(10)
        return w, v

    # ---- 1. Background Tab ----------------------------------------------------------------------
    def _build_bg_tab(self):
        w, v = self._tab_container()

        # Screen share card
        self.screen_pill = StatusPill("Idle", "neutral", dot=False)
        c = SectionCard("Screen Share", self.screen_pill)
        backend = screencap.backend_name()
        row = QHBoxLayout()
        row.setSpacing(6)
        b = QPushButton("Share Screen…")
        b.clicked.connect(lambda: self._start_screen("monitor", pick=True))
        row.addWidget(b)
        if screencap.can_share_windows():
            bw = QPushButton("Share Window…")
            bw.clicked.connect(lambda: self._start_screen("window", pick=True))
            row.addWidget(bw)
        self.screen_stop = QPushButton("Stop")
        self.screen_stop.clicked.connect(self._stop_screen)
        row.addWidget(self.screen_stop)
        c.body.addLayout(row)

        row2 = QHBoxLayout()
        row2.setSpacing(6)
        self.region_btn = QPushButton("Crop Region…")
        self.region_btn.clicked.connect(self._choose_region)
        row2.addWidget(self.region_btn)
        self.region_reset = QPushButton("Show All")
        self.region_reset.clicked.connect(lambda: self._set_region(None))
        row2.addWidget(self.region_reset)
        c.body.addLayout(row2)

        self.screen_combo = QComboBox()
        if backend in ("x11", "gdi"):
            for i, scr in enumerate(QGuiApplication.screens()):
                gm = scr.geometry()
                self.screen_combo.addItem(f"{i + 1}: {scr.name()} ({gm.width()}×{gm.height()})")
            c.body.addWidget(self.screen_combo)
        self.screen_status = _hint("Not sharing")
        c.body.addWidget(self.screen_status)
        if backend is None:
            c.body.addWidget(_hint(screencap.missing_reason()))
        self._sync_screen_ui()
        v.addWidget(c)

        # Background Blur card
        c = SectionCard("Background Blur")
        row = QHBoxLayout()
        row.setSpacing(6)
        for lab, val in (("Light", 0.25), ("Medium", 0.55), ("Strong", 0.90)):
            b = QPushButton(lab)
            b.setObjectName("segBtn")
            b.clicked.connect(lambda _=None, x=val: (self.blur_slider.set_value(x), self._set_mode("blur")))
            row.addWidget(b)
        c.body.addLayout(row)
        self.blur_slider = self._slider(c.body, "Strength", "blur_strength", 0, 1, 0.01)
        c.body.addWidget(_hint("Normalised exclusion blur keeps your silhouette halo-free."))
        v.addWidget(c)

        # Image / Video Background card
        c = SectionCard("Image & Video Backdrop")
        self._slider(c.body, "Depth blur", "bg_blur", 0, 1, 0.01)
        self._slider(c.body, "Dim backdrop", "bg_dim", 0, 0.9, 0.01)
        fit_row = QHBoxLayout()
        fl = QLabel("Scaling")
        fl.setMinimumWidth(96)
        fl.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        fit_row.addWidget(fl)
        fit = QComboBox()
        for k, lab in B.FITS.items():
            fit.addItem(lab, k)
        fit.setCurrentIndex(max(0, fit.findData(self.settings.bg_fit)))

        def on_fit(_):
            self.settings.bg_fit = fit.currentData()
            if self.provider is not None:
                self.provider.fit = self.settings.bg_fit
                self.provider._cache = None
            self.changed()
        fit.activated.connect(on_fit)
        fit_row.addWidget(fit, 1)
        c.body.addLayout(fit_row)
        v.addWidget(c)

        # Compositing & Color Harmonization card
        c = SectionCard("Scene Integration")
        self._slider(c.body, "Light wrap", "light_wrap", 0, 1, 0.01)
        self._slider(c.body, "Color match", "color_match", 0, 1, 0.01)
        c.body.addWidget(_hint("Color match gently harmonises your lighting tint to the virtual background."))

        col_row = QHBoxLayout()
        cl = QLabel("Solid backdrop")
        cl.setMinimumWidth(96)
        cl.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        col_row.addWidget(cl)
        self.solid_swatch = QPushButton("Choose colour…")
        self.solid_swatch.clicked.connect(self._pick_color)
        self._sync_solid_swatch()
        col_row.addWidget(self.solid_swatch, 1)
        c.body.addLayout(col_row)
        v.addWidget(c)

        v.addStretch(1)
        return w

    def _sync_solid_swatch(self):
        if not hasattr(self, "solid_swatch"):
            return
        r, g, b = [int(round(x * 255)) for x in self.settings.bg_color]
        hex_c = f"#{r:02x}{g:02x}{b:02x}"
        self.solid_swatch.setText(f"  {hex_c.upper()}  ·  Pick colour…")
        pm = QPixmap(14, 14)
        pm.fill(QColor(hex_c))
        self.solid_swatch.setIcon(QIcon(pm))

    def _pick_color(self):
        c = QColorDialog.getColor(QColor.fromRgbF(*self.settings.bg_color), self, "Solid Backdrop Colour")
        if c.isValid():
            self.settings.bg_color = (c.redF(), c.greenF(), c.blueF())
            self._sync_solid_swatch()
            self._fill_strip()
            self._set_mode("remove")

    # ---- 2. Layout Tab --------------------------------------------------------------------------
    def _build_layout_tab(self):
        w, v = self._tab_container()

        # On-screen layout / Cameo Bubble
        c = SectionCard("Presenter Layout & Bubble")
        f = QFormLayout()
        f.setSpacing(6)
        lay = QComboBox()
        lay.addItem("Full size — presenter over background", "full")
        lay.addItem("Cameo bubble — draggable PiP frame", "cameo")
        lay.setCurrentIndex(max(0, lay.findData(self.settings.layout)))
        self.layout_combo = lay

        def on_layout(_):
            self.settings.layout = lay.currentData()
            if self.settings.layout == "cameo":
                self.settings.cameo_x = self.settings.cameo_y = 1.0
            self.changed()
        lay.activated.connect(on_layout)
        f.addRow("Mode", lay)

        def combo(label, attr, items):
            cb = QComboBox()
            for k, lab in items.items():
                cb.addItem(lab, k)
            cb.setCurrentIndex(max(0, cb.findData(getattr(self.settings, attr))))
            cb.activated.connect(lambda _: (setattr(self.settings, attr, cb.currentData()), self.changed()))
            f.addRow(label, cb)
            return cb

        combo("Shape", "cameo_shape", CAMEO_SHAPES)
        combo("Fill", "cameo_fill", CAMEO_FILLS)
        combo("Ring", "cameo_ring", {k: k.capitalize() if k != "none" else "No ring" for k in CAMEO_RINGS})
        c.body.addLayout(f)

        self.cameo_size_slider = self._slider(c.body, "Bubble size", "cameo_size", 0.12, 0.9, 0.01)
        self._slider(c.body, "Face zoom", "cameo_zoom", 0.6, 2.5, 0.05)
        self._slider(c.body, "Ring width", "cameo_border", 0, 24, 1, fmt="{:.0f} px")

        self._toggle(c.body, "Follow my head", "cameo_follow")
        self._toggle(c.body, "Pop-out head over top edge", "cameo_pop")
        self._toggle(c.body, "Drop shadow", "cameo_shadow")

        row = QHBoxLayout()
        row.setSpacing(5)
        for lab, x, y in (("↖", 0, 0), ("↗", 1, 0), ("Centre", 0.5, 0.5), ("↙", 0, 1), ("↘", 1, 1)):
            b = QPushButton(lab)
            b.setObjectName("segBtn")
            b.setToolTip("Snap bubble position")
            b.clicked.connect(lambda _=None, x=x, y=y: self._place_cameo(x, y))
            row.addWidget(b)
        c.body.addLayout(row)
        c.body.addWidget(_hint("Drag the bubble directly on the preview to move; scroll over it to resize."))
        v.addWidget(c)

        # Lower Third Broadcast Overlay card
        c = SectionCard("Lower Third Banner")
        self.lt_toggle = self._toggle(c.body, "Show lower third on stream (Ctrl+L)", "lower_third_on",
                                      on_change=lambda _: self._sync_lt_quick_btn())
        f = QFormLayout()
        f.setSpacing(6)
        self.lt_name = QLineEdit(self.settings.lower_third_name)
        self.lt_name.setPlaceholderText("Your Name (e.g. Alex Rivera)")
        self.lt_name.textChanged.connect(lambda t: (setattr(self.settings, "lower_third_name", t), self.changed()))
        f.addRow("Name", self.lt_name)

        self.lt_sub = QLineEdit(self.settings.lower_third_sub)
        self.lt_sub.setPlaceholderText("Role / Handle (e.g. Principal Engineer · @alex)")
        self.lt_sub.textChanged.connect(lambda t: (setattr(self.settings, "lower_third_sub", t), self.changed()))
        f.addRow("Subtitle", self.lt_sub)

        self.lt_style = QComboBox()
        for k, lab in OV.LOWER_THIRD_STYLES.items():
            self.lt_style.addItem(lab, k)
        self.lt_style.setCurrentIndex(max(0, self.lt_style.findData(self.settings.lower_third_style)))
        self.lt_style.activated.connect(lambda _: (setattr(self.settings, "lower_third_style",
                                                           self.lt_style.currentData()), self.changed()))
        f.addRow("Style", self.lt_style)

        self.lt_pos = QComboBox()
        for k, lab in OV.LOWER_THIRD_POSITIONS.items():
            self.lt_pos.addItem(lab, k)
        self.lt_pos.setCurrentIndex(max(0, self.lt_pos.findData(self.settings.lower_third_pos)))
        self.lt_pos.activated.connect(lambda _: (setattr(self.settings, "lower_third_pos",
                                                         self.lt_pos.currentData()), self.changed()))
        f.addRow("Position", self.lt_pos)
        c.body.addLayout(f)
        v.addWidget(c)

        # Privacy / Hold Slate card
        c = SectionCard("Privacy & Camera Hold")
        f = QFormLayout()
        f.setSpacing(6)
        self.privacy_combo = QComboBox()
        self.privacy_combo.addItem("Live camera (Normal)", "none")
        self.privacy_combo.addItem("Freeze current frame", "freeze")
        self.privacy_combo.addItem("Studio BRB slate", "slate")
        self.privacy_combo.setCurrentIndex(max(0, self.privacy_combo.findData(self.settings.privacy_mode)))
        self.privacy_combo.activated.connect(lambda _: self._set_privacy_mode(self.privacy_combo.currentData()))
        f.addRow("Hold mode", self.privacy_combo)

        self.privacy_edit = QLineEdit(self.settings.privacy_text)
        self.privacy_edit.setPlaceholderText("Be Right Back")
        self.privacy_edit.textChanged.connect(lambda t: (setattr(self.settings, "privacy_text", t or "Be Right Back"),
                                                         self.changed()))
        f.addRow("Slate text", self.privacy_edit)
        c.body.addLayout(f)
        v.addWidget(c)

        v.addStretch(1)
        return w

    def _place_cameo(self, x, y):
        if self.settings.layout != "cameo":
            self.settings.layout = "cameo"
            self.layout_combo.setCurrentIndex(self.layout_combo.findData("cameo"))
        self.settings.cameo_x, self.settings.cameo_y = x, y
        self.changed()

    # ---- 3. Subject / Virtual Green Screen & Look Tab -------------------------------------------
    def _build_subject_tab(self):
        w, v = self._tab_container()

        # Subject Lock card
        self.lock_pill_card = StatusPill("Starting…", "neutral")
        c = SectionCard("Subject Lock (MatAnyone 2)", self.lock_pill_card)
        self._toggle(c.body, "Lock on to subject (headset & mic solid, chair out)", "subject_lock",
                     active_color=GREEN)
        row = QHBoxLayout()
        relock = QPushButton("Re-lock on me")
        relock.setIcon(IC.icon("refresh", "#eef0f6", 14))
        relock.setToolTip("Look at the camera, then click to re-detect you and your headset")
        relock.clicked.connect(lambda: self.pipe.command(lambda p: p.studio and p.studio.relock_subject()))
        row.addWidget(relock)
        edge_chk = QPushButton("Inspect Edges")
        edge_chk.setObjectName("segBtn")
        edge_chk.setToolTip("Switch monitor to Rubylith Edge Check (preview only)")
        edge_chk.clicked.connect(lambda: self._set_preview_mode(
            "program" if self.view.preview_mode == "edge" else "edge"))
        row.addWidget(edge_chk)
        c.body.addLayout(row)
        c.body.addWidget(_hint("Grounded SAM 2 + MatAnyone 2 tracks your silhouette on GPU 2 while RVM preserves hair."))
        v.addWidget(c)

        # Virtual Greenscreen Keyer card
        reset_matte = QPushButton("Reset")
        reset_matte.setObjectName("ghost")
        c = SectionCard("Virtual Greenscreen Keyer", reset_matte)
        matte_sliders = {
            "edge_refine": self._slider(c.body, "Edge refine", "edge_refine", 0, 1, 0.05),
            "spill_suppress": self._slider(c.body, "Fringe despill", "spill_suppress", 0, 1, 0.05),
            "choke": self._slider(c.body, "Choke / grow", "choke", -8, 8, 0.5, "{:+.1f} px"),
            "feather": self._slider(c.body, "Feather", "feather", 0, 10, 0.5, "{:.1f} px"),
            "clip_black": self._slider(c.body, "Clip black", "clip_black", 0, 0.5, 0.01),
            "clip_white": self._slider(c.body, "Clip white", "clip_white", 0.5, 1, 0.01),
            "temporal_smooth": self._slider(c.body, "Temporal", "temporal_smooth", 0, 0.9, 0.05,
                                            on_change=lambda x: self.pipe.command(
                                                lambda p: p.studio and setattr(p.studio.stabilizer, "strength", x))),
        }
        self._toggle(c.body, "Interior-preserving edge colour decontamination", "decontaminate")
        c.body.addWidget(_hint("Edge refine uses a 3-channel RGB guided filter to snap hair/headset boundaries. "
                               "Double-click any slider to reset."))

        def do_reset_matte():
            d = Settings()
            for k, sl in matte_sliders.items():
                sl.set_value(getattr(d, k))
        reset_matte.clicked.connect(do_reset_matte)
        v.addWidget(c)

        # Clean Plate Assist card (with auto-persistence)
        self.plate_badge = StatusPill("Not set", "neutral", dot=False)
        c = SectionCard("Clean Plate Assist", self.plate_badge)
        c.body.addWidget(_hint("Step out of frame once to capture your empty room. Held objects are rescued and "
                               "background chairs vanish. Saved automatically per camera."))
        row = QHBoxLayout()
        row.setSpacing(6)
        self.plate_btn = QPushButton("Capture clean plate (5 s)")
        self.plate_btn.setObjectName("primary")
        self.plate_btn.clicked.connect(self._capture_plate)
        row.addWidget(self.plate_btn, 1)
        clr = QPushButton("Clear")
        clr.clicked.connect(self._clear_plate)
        row.addWidget(clr)
        c.body.addLayout(row)
        self._slider(c.body, "Sensitivity", "plate_sensitivity", 0.03, 0.3, 0.01,
                     on_change=lambda x: self.pipe.command(
                         lambda p: p.studio and setattr(p.studio.plate, "threshold", x)))
        self._slider(c.body, "Furniture cut", "plate_furniture", 0, 1, 0.05,
                     on_change=lambda x: self.pipe.command(
                         lambda p: p.studio and setattr(p.studio.plate, "furniture", x)))
        v.addWidget(c)

        # Studio Look & Colour Grading card
        reset_look = QPushButton("Reset")
        reset_look.setObjectName("ghost")
        c = SectionCard("Studio Look & Colour Grade", reset_look)
        prow = QHBoxLayout()
        prow.setSpacing(5)
        for pname, pvals in LOOK_PRESETS.items():
            b = QPushButton(pname)
            b.setObjectName("segBtn")
            b.clicked.connect(lambda _=None, vals=pvals: self._apply_look_preset(vals))
            prow.addWidget(b)
        c.body.addLayout(prow)

        self._slider(c.body, "Exposure", "exposure", -1.0, 1.0, 0.02, "{:+.2f}")
        self._slider(c.body, "Contrast", "contrast", 0.5, 1.5, 0.02)
        self._slider(c.body, "Saturation", "saturation", 0.0, 2.0, 0.02)
        self._slider(c.body, "Warmth", "temperature", -1.0, 1.0, 0.02, "{:+.2f}")
        self._slider(c.body, "Sharpen", "sharpen", 0.0, 1.0, 0.02)
        self._slider(c.body, "Skin smooth", "skin_smooth", 0.0, 1.0, 0.02)
        self._slider(c.body, "Key light", "relight", 0.0, 1.0, 0.02)
        self._slider(c.body, "Vignette", "vignette", 0.0, 1.0, 0.02)
        self._slider(c.body, "Denoise", "denoise", 0.0, 1.0, 0.02)
        reset_look.clicked.connect(lambda: self._apply_look_preset(LOOK_PRESETS["Natural"]))
        v.addWidget(c)

        # Fallback semantic guard & chair card
        c = SectionCard("Fallback Guard & Chair")
        self._toggle(c.body, "Semantic accessory guard (fallback)", "keep_accessories")
        row = QHBoxLayout()
        cl = QLabel("Chair mode")
        cl.setMinimumWidth(96)
        cl.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        row.addWidget(cl)
        self.chair_combo = QComboBox()
        for k, lab in (("auto", "Auto (AI)"), ("remove", "Remove chair"), ("keep", "Keep chair (needs plate)")):
            self.chair_combo.addItem(lab, k)
        self.chair_combo.setCurrentIndex(max(0, self.chair_combo.findData(self.settings.chair)))

        def on_chair(_):
            self.settings.chair = self.chair_combo.currentData()
            if self.settings.chair == "keep":
                self._on_info("Keep Chair uses the Clean Plate — capture your empty room above.")
            self.changed()
        self.chair_combo.activated.connect(on_chair)
        row.addWidget(self.chair_combo, 1)
        c.body.addLayout(row)
        v.addWidget(c)

        v.addStretch(1)
        return w

    def _apply_look_preset(self, vals: dict):
        for k, v in vals.items():
            if k in self._slider_map:
                self._slider_map[k].set_value(v)
            else:
                setattr(self.settings, k, v)
        self.changed()

    def _capture_plate(self):
        self._countdown = 5
        uri = self.cfg.get("source")
        save_path = _plate_cache_path(uri, self.preset.width, self.preset.height)

        def tick():
            if self._countdown > 0:
                self.plate_btn.setText(f"Step out of frame… {self._countdown}s")
                self._countdown -= 1
                QTimer.singleShot(1000, tick)
            else:
                self.plate_btn.setText("Capturing plate…")
                self.pipe.command(lambda p: p.studio and p.studio.start_plate_capture(save_path))
        tick()

    def _clear_plate(self):
        self.pipe.command(lambda p: p.studio and p.studio.clear_plate(True))
        self.plate_btn.setText("Capture clean plate (5 s)")
        self._on_info("Clean plate cleared.")

    # ---- 4. Fun Tab -----------------------------------------------------------------------------
    def _build_fun_tab(self):
        from .props import LABELS, PROPS
        w, v = self._tab_container()
        clear_btn = QPushButton("Clear All")
        clear_btn.setObjectName("ghost")
        c = SectionCard("Face-Tracked Props", clear_btn)
        c.body.addWidget(_hint("Animated AR overlays powered by BlazeFace. Hides cleanly on sharp profile turns."))

        grid = QGridLayout()
        grid.setSpacing(6)
        self._prop_checks = {}
        for idx, name in enumerate(PROPS):
            cb = QCheckBox(LABELS[name])
            cb.setChecked(name in self.settings.fun_props)
            cb.toggled.connect(lambda val, n=name: self._on_prop(n, val))
            grid.addWidget(cb, idx // 2, idx % 2)
            self._prop_checks[name] = cb
        c.body.addLayout(grid)

        def clear_props():
            for cb in self._prop_checks.values():
                cb.setChecked(False)
        clear_btn.clicked.connect(clear_props)

        f = QFormLayout()
        self.bubble_edit = QLineEdit(self.settings.bubble_text)
        self.bubble_edit.setMaxLength(40)
        self.bubble_edit.editingFinished.connect(self._on_bubble_text)
        f.addRow("Bubble text", self.bubble_edit)
        c.body.addLayout(f)
        v.addWidget(c)
        v.addStretch(1)
        return w

    def _on_prop(self, name, on):
        props = [p for p in self.settings.fun_props if p != name]
        if on:
            props.append(name)
        self.settings.fun_props = props
        self.changed()

    def _on_bubble_text(self):
        self.settings.bubble_text = self.bubble_edit.text().strip() or "HELLO!"
        self.changed()

    # ---- 5. Camera Tab --------------------------------------------------------------------------
    def _build_camera_tab(self):
        w, v = self._tab_container()

        c = SectionCard("Smart Framing (Software)")
        self._toggle(c.body, "Auto-frame: crop and smoothly follow me", "auto_frame")
        self._slider(c.body, "Zoom", "frame_zoom", 1.0, 3.0, 0.05, "{:.2f}×")
        self._slider(c.body, "Smoothness", "frame_speed", 0.02, 0.30, 0.01)
        self._toggle(c.body, "Mirror camera (keeps screen shares readable)", "mirror")
        v.addWidget(c)

        self.uvc_card = SectionCard("Camera Hardware (UVC / OBSBOT)")
        self.uvc_layout = self.uvc_card.body
        v.addWidget(self.uvc_card)

        c = SectionCard("High Frame Rate Exposure")
        self.exposure_lock = ToggleSwitch("Lock shutter exposure to frame rate", False)
        self.exposure_lock.toggled.connect(self._lock_exposure)
        c.body.addWidget(self.exposure_lock)
        c.body.addWidget(_hint("Caps shutter speed at 1/FPS so dim rooms don't silently drop 100/120 fps cameras to 30 fps."))
        v.addWidget(c)

        v.addStretch(1)
        return w

    def _load_uvc(self, dev):
        while self.uvc_layout.count():
            it = self.uvc_layout.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
            elif it.layout():
                QWidget().setLayout(it.layout())
        self.uvc_dev = dev
        self.uvc_ctrls = uvc.list_controls(dev) if dev and dev.startswith("/dev/video") else {}
        self._uvc_sliders = {}
        if not self.uvc_ctrls:
            self.uvc_layout.addWidget(_hint("No UVC hardware controls available for this source."))
            return
        for name, label in (("zoom_absolute", "Optical zoom"), ("pan_absolute", "Gimbal pan"),
                            ("tilt_absolute", "Gimbal tilt"), ("brightness", "Brightness"), ("gain", "ISO / Gain"),
                            ("sharpness", "Sharpness"), ("white_balance_temperature", "White bal. K")):
            ctrl = self.uvc_ctrls.get(name)
            if ctrl is None or ctrl.type != "int":
                continue
            step = max(1, ctrl.step)
            ps = ProSlider(label, ctrl.min, ctrl.max, step, ctrl.value, default=ctrl.value, fmt="{:.0f}",
                           on_change=lambda val, n=name: uvc.set_control(self.uvc_dev, n, int(round(val))))
            self.uvc_layout.addWidget(ps)
            self._uvc_sliders[name] = ps
        row = QHBoxLayout()
        if "pan_absolute" in self.uvc_ctrls:
            b = QPushButton("Centre Gimbal")
            b.clicked.connect(lambda: [self._uvc_sliders[n].set_value(0) for n in ("pan_absolute", "tilt_absolute")
                                       if n in self._uvc_sliders])
            row.addWidget(b)
        for name, label in (("focus_automatic_continuous", "Autofocus"), ("white_balance_automatic", "Auto WB")):
            ctrl = self.uvc_ctrls.get(name)
            if ctrl is not None:
                cb = QCheckBox(label)
                cb.setChecked(bool(ctrl.value))
                cb.toggled.connect(lambda on, n=name: uvc.set_control(self.uvc_dev, n, int(on)))
                row.addWidget(cb)
        self.uvc_layout.addLayout(row)

    def _lock_exposure(self, on):
        if not self.uvc_dev or not self.uvc_ctrls:
            return
        if on:
            uvc.lock_exposure_for_fps(self.uvc_dev, self.preset.fps, self.uvc_ctrls)
        else:
            uvc.auto_exposure(self.uvc_dev, self.uvc_ctrls)

    # ---- 6. Audio Tab ---------------------------------------------------------------------------
    def _build_audio_tab(self):
        from .audio import NoiseRemovalMic, list_microphones
        self.mic = NoiseRemovalMic()
        w, v = self._tab_container()

        self.mic_pill = StatusPill("Off", "neutral", dot=False)
        c = SectionCard("AI Noise Removal Mic", self.mic_pill)
        self.mic_combo = QComboBox()
        self.mic_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.mic_combo.setMinimumContentsLength(12)
        self.mic_combo.addItem("System default input", None)
        for name, desc in list_microphones():
            self.mic_combo.addItem(desc, name)
        i = self.mic_combo.findData(self.cfg.get("mic"))
        if i >= 0:
            self.mic_combo.setCurrentIndex(i)
        c.body.addWidget(self.mic_combo)

        self._slider(c.body, "Reduction dB", None, 6, 100, 1, "{:.0f} dB",
                     value=self.cfg.get("mic_atten", 100), on_change=self._on_atten)

        self.mic_btn = QPushButton("AI Noise Removal: OFF")
        self.mic_btn.setObjectName("live")
        self.mic_btn.setIcon(IC.icon("mic", "#eef0f6", 15))
        self.mic_btn.setCheckable(True)
        self.mic_btn.setEnabled(NoiseRemovalMic.available())
        self.mic_btn.toggled.connect(self._toggle_mic)
        c.body.addWidget(self.mic_btn)

        self.mic_state = _hint("")
        c.body.addWidget(self.mic_state)

        f = QFormLayout()
        f.setSpacing(6)
        self.raw_meter = LevelBar()
        self.ai_meter = LevelBar()
        f.addRow("Raw input", self.raw_meter)
        f.addRow("After AI", self.ai_meter)
        c.body.addLayout(f)
        self.mic_combo.currentIndexChanged.connect(self._on_mic_input)
        v.addWidget(c)

        c = SectionCard("Recording Track Levels")
        f = QFormLayout()
        f.setSpacing(6)
        self.mic_meter2 = LevelBar()
        self.desk_meter2 = LevelBar()
        self.rec_src_label = _hint("")
        f.addRow("Track 1 · Mic", self.mic_meter2)
        f.addRow("Track 2 · Desktop", self.desk_meter2)
        c.body.addLayout(f)
        c.body.addWidget(self.rec_src_label)
        c.body.addWidget(_hint("Ideal speech peaks: −18 to −6 dBFS. Click a meter to clear its red clip LED."))
        v.addWidget(c)

        v.addStretch(1)
        return w

    def _on_atten(self, x):
        self.cfg["mic_atten"] = int(x)
        if getattr(self, "mic_btn", None) is not None and self.mic_btn.isChecked():
            QTimer.singleShot(400, lambda: self._toggle_mic(True))

    def _on_mic_input(self, _):
        self.cfg["mic"] = self.mic_combo.currentData()
        self.changed()
        if self.mic_btn.isChecked():
            self._toggle_mic(True)
        else:
            self._update_meters(restart=True)

    def _toggle_mic(self, on):
        if on:
            self.mic.start(self.mic_combo.currentData(), self.cfg.get("mic_atten", 100))
            self.cfg["mic"] = self.mic_combo.currentData()
        else:
            self.mic.stop()
        self.cfg["mic_on"] = bool(on)
        self.changed()
        self.mic_btn.setText("AI Noise Removal: ON" if on else "AI Noise Removal: OFF")
        self.mic_pill.set_state("Active" if on else "Off", "green" if on else "neutral", dot=on)
        self.mic_state.setText(
            "<b>Active.</b> Choose <b>“R9700 Broadcast Mic (AI noise removal)”</b> in OBS, Discord, or Zoom." if on else
            "<b>Off.</b> Turn on to publish the DeepFilterNet3 noise-removed virtual microphone.")
        QTimer.singleShot(800, lambda: self._update_meters(restart=True))

    def _fill_audio_combos(self):
        from .audio import list_microphones
        from .media import list_outputs
        cur_mic = self.audio_combo.currentData() or self.cfg.get("rec_audio", "auto")
        cur_desk = self.desk_combo.currentData() or self.cfg.get("rec_desktop", "none")
        self.audio_combo.clear()
        for k, lab in (("auto", "Auto (AI mic if active)"), ("studio", "R9700 Broadcast Mic (AI)"),
                       ("default", "System default microphone")):
            self.audio_combo.addItem(lab, k)
        for name, desc in list_microphones():
            self.audio_combo.addItem(desc, name)
        self.audio_combo.addItem("No sound", "none")
        i = self.audio_combo.findData(cur_mic)
        if i < 0:
            self.audio_combo.addItem(f"(disconnected) {cur_mic}", cur_mic)
            i = self.audio_combo.count() - 1
        self.audio_combo.setCurrentIndex(i)

        self.desk_combo.clear()
        self.desk_combo.addItem("Off", "none")
        self.desk_combo.addItem("System default output", "default")
        for name, desc in list_outputs():
            self.desk_combo.addItem(desc, name)
        self.desk_combo.setCurrentIndex(max(0, self.desk_combo.findData(cur_desk)))
        self._update_meters(restart=True)

    def _meter_targets(self, keys):
        from .media import STUDIO_MIC_NODE, resolve_audio, resolve_desktop
        t = {}
        if "mic" in keys:
            t["mic"] = resolve_audio(self.audio_combo.currentData())
        if "desk" in keys:
            t["desk"] = resolve_desktop(self.desk_combo.currentData())
        if "raw" in keys:
            t["raw"] = self.mic_combo.currentData() or "@default"
        if "ai" in keys:
            t["ai"] = STUDIO_MIC_NODE if self.mic.running else None
        return t

    def _meter_bars(self):
        return {"mic": (self.mic_meter, self.mic_meter2, self.mini_mic),
                "desk": (self.desk_meter, self.desk_meter2, self.mini_desk),
                "raw": (self.raw_meter,), "ai": (self.ai_meter,)}

    def _update_meters(self, restart=False):
        if not hasattr(self, "tabs") or not hasattr(self, "desk_combo") or not hasattr(self, "raw_meter"):
            return
        from .audio import LevelMeter
        cur = self.tabs.currentWidget()
        keys = set()
        if cur is self._out_tab or self.recording:
            keys |= {"mic", "desk"}
        if cur is self._audio_tab:
            keys |= {"mic", "desk", "raw", "ai"}
        targets = self._meter_targets(keys)
        for kind, bars in self._meter_bars().items():
            m = self.meters.get(kind)
            tgt = targets.get(kind)
            if m is not None and (restart or m.target != tgt or not m.alive or m.missing):
                m.stop()
                self.meters.pop(kind)
                m = None
            if tgt and m is None:
                try:
                    self.meters[kind] = LevelMeter(tgt)
                except Exception as e:  # noqa: BLE001
                    self._on_error(f"Level meter: {e}")
            for b in bars:
                b.active = kind in self.meters
                b.update()
        self.mini_meters.setVisible(self.recording)
        self.mini_desk.setVisible("desk" in self.meters)
        if hasattr(self, "rec_src_label"):
            mic = self.audio_combo.currentText() if self.audio_combo.currentData() != "none" else "muted"
            desk = self.desk_combo.currentText()
            self.rec_src_label.setText(f"Routing: {mic}  ·  Desktop: {desk}")
        if self.meters:
            self.meter_timer.start()
        else:
            self.meter_timer.stop()

    def _tick_meters(self):
        self._meter_ticks = getattr(self, "_meter_ticks", 0) + 1
        if self._meter_ticks % 50 == 0 and any(m.missing for m in self.meters.values()):
            self._update_meters()
        for kind, bars in self._meter_bars().items():
            m = self.meters.get(kind)
            for b in bars:
                b.active = m is not None
                if m is not None:
                    b.set_peak(m.peak)

    # ---- 7. Output Tab --------------------------------------------------------------------------
    def _build_output_tab(self):
        import torch
        from .media import find_loopback
        w, v = self._tab_container()

        # Virtual Cameras card
        c = SectionCard("Virtual Cameras")
        c.body.addWidget(_hint(
            "<b>PipeWire Camera</b> (top bar): driver-free, up to 120 fps, carries true <b>RGBA alpha</b> "
            "straight into OBS Studio (Video Capture Device → PipeWire)."))
        v4_ok = bool(find_loopback())
        c.body.addWidget(_hint(
            "<b>V4L2 Camera</b> (/dev/video42, YUYV) for Zoom, Discord & Teams: "
            + ("<span style='color:#22c55e'>Installed</span>" if v4_ok
               else "run <tt>sudo scripts/setup-virtualcam.sh</tt> once.")))
        self.v4a_btn = QPushButton("V4L2 Alpha Camera (OBS ABGR32)")
        self.v4a_btn.setObjectName("live")
        self.v4a_btn.setIcon(IC.icon("broadcast", "#d8dde8", 15))
        self.v4a_btn.setCheckable(True)
        self.v4a_btn.toggled.connect(lambda on: self._set_output("v4l2alpha", on))
        c.body.addWidget(self.v4a_btn)
        v.addWidget(c)

        # Recording card
        c = SectionCard("Recording & Snapshots")
        self.codec_combo = QComboBox()
        self.codec_combo.addItem("HEVC (R9700 VCN Hardware)", "hevc")
        self.codec_combo.addItem("H.264 (R9700 VCN Hardware)", "h264")
        self.codec_combo.addItem("ProRes 4444 + Alpha (Resolve / Kdenlive)", "prores4444")
        c.body.addWidget(self.codec_combo)

        f = QFormLayout()
        f.setSpacing(6)
        self.audio_combo = QComboBox()
        self.desk_combo = QComboBox()
        for cb in (self.audio_combo, self.desk_combo):
            cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(12)
            cb.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.audio_combo.activated.connect(lambda _: (self._cfg_set("rec_audio", self.audio_combo.currentData()),
                                                      self._update_meters(restart=True)))
        mic_row = QHBoxLayout()
        mic_row.setSpacing(4)
        mic_row.addWidget(self.audio_combo, 1)
        rescan = QPushButton("")
        rescan.setObjectName("toolBtn")
        rescan.setIcon(IC.icon("refresh", "#c4cbe0", 14))
        rescan.setToolTip("Rescan audio devices")
        rescan.clicked.connect(self._fill_audio_combos)
        mic_row.addWidget(rescan)
        f.addRow("Track 1 · Mic", mic_row)
        self.mic_meter = LevelBar()
        f.addRow("", self.mic_meter)

        self.desk_combo.activated.connect(lambda _: (self._cfg_set("rec_desktop", self.desk_combo.currentData()),
                                                     self._update_meters(restart=True)))
        f.addRow("Track 2 · Desk", self.desk_combo)
        self.desk_meter = LevelBar()
        f.addRow("", self.desk_meter)
        self._fill_audio_combos()

        self.snap_timer = QComboBox()
        for secs, lab in ((0, "Instant"), (3, "3 s countdown"), (5, "5 s countdown")):
            self.snap_timer.addItem(lab, secs)
        self.snap_timer.setCurrentIndex(max(0, self.snap_timer.findData(self.cfg.get("snap_timer", 0))))
        self.snap_timer.activated.connect(lambda _: self._cfg_set("snap_timer", self.snap_timer.currentData()))
        f.addRow("Snap timer", self.snap_timer)
        c.body.addLayout(f)

        self.audio_sync = ProSlider("Lip-sync trim", -200, 200, 5, int(self.cfg.get("rec_audio_adj", 0)),
                                    default=0, fmt="{:+.0f} ms",
                                    on_change=lambda vv: self._cfg_set("rec_audio_adj", int(vv)))
        c.body.addWidget(self.audio_sync)

        # Quick folder links
        frow = QHBoxLayout()
        frow.setSpacing(6)
        b_rec = QPushButton("Open Recordings")
        b_rec.setIcon(IC.icon("folder", "#c4cbe0", 14))
        b_rec.clicked.connect(lambda: _open_folder(RECORD_DIR))
        b_snap = QPushButton("Open Snapshots")
        b_snap.setIcon(IC.icon("folder", "#c4cbe0", 14))
        b_snap.clicked.connect(lambda: _open_folder(PICTURES_DIR))
        frow.addWidget(b_rec)
        frow.addWidget(b_snap)
        c.body.addLayout(frow)
        c.body.addWidget(_hint("Mic & desktop audio record as separate tracks (1 & 2) for clean mixing in Resolve / Kdenlive."))
        v.addWidget(c)

        # GPU Acceleration card
        c = SectionCard("AMD ROCm GPU Acceleration")
        self.gpu_checks = []
        for i in range(self.n_gpus):
            cb = QCheckBox(f"GPU {i}: {torch.cuda.get_device_name(i)}")
            cb.setChecked(f"cuda:{i}" in self.gpus)
            cb.toggled.connect(self._on_gpus)
            c.body.addWidget(cb)
            self.gpu_checks.append(cb)
        c.body.addWidget(_hint("GPU 0 runs realtime matting + compositing; GPU 1 runs Subject Lock & Studio multi-GPU."))
        v.addWidget(c)

        v.addStretch(1)
        return w

    def _on_gpus(self, _):
        self.gpus = [f"cuda:{i}" for i, c in enumerate(self.gpu_checks) if c.isChecked()] or ["cuda:0"]
        self._apply_engine()
        self.changed()

    # ---- shutdown -------------------------------------------------------------------------------
    def closeEvent(self, e):
        if self.screen_pending is not None:
            self.screen_pending.cancel()
        self._save_config()
        for m in self.meters.values():
            m.stop()
        self.meters.clear()
        self.mic.stop()
        self.pipe.stop()
        if self.provider is not None:
            self.provider.close()
        st = self.pipe.studio
        if st is not None and hasattr(st.engine, "close"):
            st.engine.close()
        super().closeEvent(e)


def main():
    from PyQt6.QtGui import QPalette
    os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
    app = QApplication(sys.argv)
    app.setApplicationName("R9700 Broadcast Studio")
    app.setDesktopFileName("r9700-broadcast")
    app.setFont(QFont("Noto Sans", 10))
    pal = app.palette()
    pal.setColor(QPalette.ColorRole.Window, QColor(BG_ROOT))
    pal.setColor(QPalette.ColorRole.WindowText, QColor(TEXT_PRIMARY))
    pal.setColor(QPalette.ColorRole.Base, QColor("#12141b"))
    pal.setColor(QPalette.ColorRole.Text, QColor(TEXT_PRIMARY))
    app.setPalette(pal)
    w = Main()
    w.view.setFocus()
    w.show()
    snap = os.environ.get("R9700_BROADCAST_SNAPSHOT")
    if snap:
        path, secs, *acts = snap.split(":")
        for i, act in enumerate(",".join(acts).split(",") if acts else []):
            QTimer.singleShot(int(float(secs) * 400) + 300 * i, lambda a=act: _test_action(w, a))
        QTimer.singleShot(int(float(secs) * 1000), lambda: (w.grab().save(path), w.close()))
    sys.exit(app.exec())


def _test_action(w: Main, action: str):
    """Scripted UI actions for headless screenshot tests."""
    if action.startswith("tile="):
        name = action[5:].lower()
        for i in range(w.strip.count()):
            it = w.strip.item(i)
            if name in it.text().lower():
                w.strip.setCurrentItem(it)
                w._on_tile(it)
                return
    elif action == "pipewire":
        w.pw_btn.setChecked(True)
    elif action == "v4l2alpha":
        w.v4a_btn.setChecked(True)
    elif action == "v4l2":
        w.v4_btn.setChecked(True)
    elif action.startswith("import="):
        w._import(action[7:].split(";"))
    elif action.startswith("tab="):
        tabs = w.findChild(QTabWidget)
        for i in range(tabs.count()):
            if tabs.tabText(i).lower() == action[4:]:
                tabs.setCurrentIndex(i)
    elif action.startswith("tool="):
        w._set_tool(action[5:])
    elif action.startswith("draw="):
        tool, *xy = action[5:].split(";")
        x0, y0, x1, y1 = (float(t) for t in xy)
        w._set_tool(tool)
        w.ann.press(x0, y0)
        for i in range(1, 11):
            w.ann.move(x0 + (x1 - x0) * i / 10, y0 + (y1 - y0) * i / 10, pressed=True)
        w.ann.release(x1, y1)
    elif action.startswith("layout="):
        w.layout_combo.setCurrentIndex(w.layout_combo.findData(action[7:]))
        w.layout_combo.activated.emit(w.layout_combo.currentIndex())
    elif action.startswith("cameo="):
        x, y = (float(t) for t in action[6:].split(";"))
        w._place_cameo(x, y)
    elif action.startswith("bgblur="):
        w.settings.bg_blur = float(action[7:])
    elif action == "vertical":
        w.vert_btn.setChecked(True)
    elif action.startswith("recmode="):
        w.rec_mode_combo.setCurrentIndex(w.rec_mode_combo.findData(action[8:]))
        w.rec_mode_combo.activated.emit(w.rec_mode_combo.currentIndex())
    elif action.startswith("vx="):
        w.vframe.x = float(action[3:])
        w._on_vframe_moved(False)
    elif action.startswith("preview="):
        w._set_preview_mode(action[8:])
    elif action.startswith("lt="):
        parts = action[3:].split(";")
        w.settings.lower_third_name = parts[0]
        w.settings.lower_third_sub = parts[1] if len(parts) > 1 else ""
        w.settings.lower_third_on = True
        w._sync_controls_from_settings()
    elif action.startswith("hold="):
        w._set_privacy_mode(action[5:])
    elif action == "rec":
        w.rec_btn.setChecked(True)
    elif action == "stop":
        w.rec_btn.setChecked(False)
    elif action == "wait":
        pass
    elif action == "meters":
        print("METERS", {k: (m.target, m.alive, round(m.peak, 4)) for k, m in w.meters.items()},
              "tab_width_ok", w._out_tab.widget().width() <= w._out_tab.viewport().width(), flush=True)
