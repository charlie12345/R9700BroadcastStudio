"""Commercial studio UI components: SectionCard, ProSlider, ToggleSwitch, StatusPill, BroadcastMeter."""
from __future__ import annotations

import math
import time

from PyQt6.QtCore import QPointF, QRect, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen
from PyQt6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QSlider,
                             QVBoxLayout, QWidget)

from .theme import ACCENT, AMBER, BLUE, GREEN, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY


class SectionCard(QFrame):
    """Elevated dark surface card with an accent header bar, optional status pill or action button."""

    def __init__(self, title: str, right_widget: QWidget | None = None, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 10, 12, 12)
        outer.setSpacing(8)

        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(7)
        bar = QFrame()
        bar.setFixedSize(3, 13)
        bar.setStyleSheet(f"background: {ACCENT}; border-radius: 1.5px; border: none;")
        head.addWidget(bar)
        lab = QLabel(title.upper())
        lab.setObjectName("cardTitle")
        head.addWidget(lab, 1)
        if right_widget is not None:
            head.addWidget(right_widget)
        outer.addLayout(head)

        self.body = QVBoxLayout()
        self.body.setContentsMargins(0, 2, 0, 0)
        self.body.setSpacing(7)
        outer.addLayout(self.body)


class StatusPill(QFrame):
    """Compact telemetry/status pill with a colored indicator dot."""

    TONES = {
        "neutral": ("#242938", "#353d54", "#9aa3ba", "#7c86a3"),
        "green": ("rgba(34, 197, 94, 0.14)", "rgba(34, 197, 94, 0.42)", "#86efac", GREEN),
        "red": ("rgba(230, 41, 66, 0.18)", "rgba(230, 41, 66, 0.55)", "#fda4af", ACCENT),
        "amber": ("rgba(245, 158, 11, 0.15)", "rgba(245, 158, 11, 0.45)", "#fde68a", AMBER),
        "blue": ("rgba(59, 130, 246, 0.15)", "rgba(59, 130, 246, 0.45)", "#93c5fd", BLUE),
    }

    def __init__(self, text: str = "", tone: str = "neutral", dot: bool = True, parent=None):
        super().__init__(parent)
        h = QHBoxLayout(self)
        h.setContentsMargins(8, 3, 9, 3)
        h.setSpacing(6)
        self._dot = QFrame()
        self._dot.setFixedSize(7, 7)
        self._dot.setVisible(dot)
        h.addWidget(self._dot)
        self._lab = QLabel(text)
        self._lab.setStyleSheet("font-size: 11px; font-weight: 600; font-family: 'JetBrains Mono', monospace; background: transparent;")
        h.addWidget(self._lab)
        self.set_state(text, tone, dot)

    def set_state(self, text: str, tone: str = "neutral", dot: bool = True):
        bg, bd, fg, dc = self.TONES.get(tone, self.TONES["neutral"])
        self.setStyleSheet(f"QFrame {{ background: {bg}; border: 1px solid {bd}; border-radius: 10px; }}")
        self._dot.setVisible(dot)
        self._dot.setStyleSheet(f"background: {dc}; border-radius: 3.5px; border: none;")
        self._lab.setText(text)
        self._lab.setStyleSheet(f"color: {fg}; font-size: 11px; font-weight: 600; "
                                f"font-family: 'JetBrains Mono', monospace; border: none; background: transparent;")


class ToggleSwitch(QWidget):
    """Smooth modern broadcast toggle switch with optional label."""

    toggled = pyqtSignal(bool)

    def __init__(self, text: str = "", checked: bool = False, active_color: str = ACCENT, parent=None):
        super().__init__(parent)
        self._checked = bool(checked)
        self._active_color = active_color
        self._text = text
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Expanding if text else QSizePolicy.Policy.Fixed,
                           QSizePolicy.Policy.Fixed)
        self.setMinimumHeight(24)
        if not text:
            self.setFixedWidth(40)

    def isChecked(self) -> bool:  # noqa: N802
        return self._checked

    def setChecked(self, val: bool):  # noqa: N802
        val = bool(val)
        if self._checked != val:
            self._checked = val
            self.update()
            self.toggled.emit(val)

    def mouseReleaseEvent(self, e):  # noqa: N802
        if e.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self.setChecked(not self._checked)
        super().mouseReleaseEvent(e)

    def paintEvent(self, _):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        h = self.height()
        tw, th = 36, 20
        tx = self.width() - tw - 1 if self._text else 2
        ty = (h - th) / 2.0

        if self._text:
            p.setPen(QColor(TEXT_PRIMARY if self.isEnabled() else TEXT_MUTED))
            p.drawText(QRectF(0, 0, max(0, tx - 10), h),
                       Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self._text)

        track = QRectF(tx, ty, tw, th)
        if self._checked and self.isEnabled():
            p.setBrush(QColor(self._active_color))
            p.setPen(Qt.PenStyle.NoPen)
        else:
            p.setBrush(QColor("#202534"))
            p.setPen(QPen(QColor("#394159"), 1.2))
        p.drawRoundedRect(track, th / 2.0, th / 2.0)

        r = th - 6
        kx = tx + tw - r - 3 if self._checked else tx + 3
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#ffffff" if self.isEnabled() else "#6c7388"))
        p.drawEllipse(QRectF(kx, ty + 3, r, r))
        p.end()


class _ResetSlider(QSlider):
    doubleClicked = pyqtSignal()

    def mouseDoubleClickEvent(self, e):  # noqa: N802
        self.doubleClicked.emit()
        e.accept()


class ProSlider(QWidget):
    """Commercial NLE slider with tabular numeric readout pill and double-click-to-reset."""

    def __init__(self, label: str, lo: float, hi: float, step: float, value: float,
                 default: float | None = None, fmt: str = "{:.2f}", on_change=None, parent=None):
        super().__init__(parent)
        self._step = step
        self._fmt = fmt
        self._default = value if default is None else default
        self._on_change = on_change

        h = QHBoxLayout(self)
        h.setContentsMargins(0, 1, 0, 1)
        h.setSpacing(8)

        self.label_w = QLabel(label)
        self.label_w.setMinimumWidth(96)
        self.label_w.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        self.label_w.setToolTip(f"Double-click slider to reset ({fmt.format(self._default)})")
        h.addWidget(self.label_w)

        self.slider = _ResetSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(int(round(lo / step)), int(round(hi / step)))
        self.slider.setValue(int(round(value / step)))
        self.slider.setToolTip(f"Double-click to reset to {fmt.format(self._default)}")
        self.slider.valueChanged.connect(self._changed)
        self.slider.doubleClicked.connect(self.reset_default)
        h.addWidget(self.slider, 1)

        self.val_lab = QLabel(fmt.format(value))
        self.val_lab.setObjectName("valPill")
        self.val_lab.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.val_lab.setFixedWidth(54)
        self.val_lab.setToolTip("Double-click slider to reset")
        h.addWidget(self.val_lab)

    def _changed(self, iv: int):
        x = iv * self._step
        self.val_lab.setText(self._fmt.format(x))
        if self._on_change:
            self._on_change(x)

    def set_value(self, x: float):
        self.slider.setValue(int(round(x / self._step)))

    def value(self) -> float:
        return self.slider.value() * self._step

    def reset_default(self):
        self.set_value(self._default)

    def setEnabled(self, on: bool):  # noqa: N802
        super().setEnabled(on)
        self.slider.setEnabled(on)


class LevelBar(QWidget):
    """Broadcast dBFS peak meter (-60..0 dBFS) with smooth gradient, 1 s peak hold, and clickable clip LED."""

    def __init__(self, height: int = 14, label: bool = True, parent=None):
        super().__init__(parent)
        self.setFixedHeight(height)
        self.setMinimumWidth(44)
        self.db = -90.0
        self.hold, self._hold_t = -90.0, 0.0
        self.clipped = False
        self.label = label
        self.active = False
        self.setToolTip("Audio level (dBFS) · Click to clear clip indicator")

    @staticmethod
    def _x(db: float, w: int) -> int:
        return int(w * min(1.0, max(0.0, (db + 60.0) / 60.0)))

    def set_peak(self, peak: float):
        db = 20.0 * math.log10(max(peak, 1e-5))
        self.db = db if db > self.db else max(db, self.db - 1.6)
        if db >= -0.5:
            self.clipped = True
        now = time.monotonic()
        if db >= self.hold or now - self._hold_t > 1.0:
            self.hold, self._hold_t = db, now
        self.update()

    def mousePressEvent(self, e):  # noqa: N802
        self.clipped = False
        self.update()
        super().mousePressEvent(e)

    def paintEvent(self, _):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        clip_w = 8 if self.label else 0
        txt_w = 48 if self.label else 0
        w = max(12, self.width() - txt_w - clip_w - (4 if self.label else 0))
        h = self.height()
        r = min(3.5, h / 2.0)

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#11131a"))
        p.drawRoundedRect(QRectF(0, 0, w, h), r, r)

        if self.active:
            x = self._x(self.db, w)
            if x > 0:
                grad = QLinearGradient(0, 0, w, 0)
                grad.setColorAt(0.0, QColor("#16a34a"))
                grad.setColorAt(0.75, QColor("#22c55e"))
                grad.setColorAt(0.84, QColor("#eab308"))
                grad.setColorAt(0.95, QColor("#ef4444"))
                grad.setColorAt(1.0, QColor("#ff2e4c"))
                p.setBrush(grad)
                p.drawRoundedRect(QRectF(0, 0, x, h), r, r)
            hx = self._x(self.hold, w)
            if hx > 2:
                p.setBrush(QColor("#ffffff"))
                p.drawRect(QRectF(max(0, hx - 2), 1, 2, max(1, h - 2)))

        # Subtle dB grid ticks
        p.setPen(QPen(QColor(0, 0, 0, 120), 1))
        for db in (-48, -36, -24, -12, -6):
            tx = self._x(db, w)
            p.drawLine(tx, 1, tx, h - 1)

        if self.label:
            # Clip LED
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#ff2e4c" if (self.active and self.clipped) else "#1f2433"))
            p.drawRoundedRect(QRectF(w + 3, 2, clip_w - 2, h - 4), 2, 2)
            # Numeric readout
            f = QFont("JetBrains Mono")
            f.setPixelSize(10)
            p.setFont(f)
            p.setPen(QColor("#ff6b7d" if (self.active and self.clipped) else TEXT_SECONDARY))
            txt = (f"{self.db:4.0f} dB" if self.db > -60 else " −∞ dB") if self.active else "  off"
            p.drawText(QRect(w + clip_w + 4, 0, txt_w, h),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, txt)
        p.end()
