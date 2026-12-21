"""Crisp HiDPI vector icons and studio mode tiles drawn with QPainter.

Eliminates inconsistent system emojis across toolbars, tabs, and broadcast buttons so every
control shares a unified commercial studio aesthetic.
"""
from __future__ import annotations

import math

from PyQt6.QtCore import QPointF, QRect, QRectF, Qt
from PyQt6.QtGui import (QBrush, QColor, QFont, QIcon, QLinearGradient, QPainter, QPainterPath, QPen,
                         QPixmap, QPolygonF, QRadialGradient)

from .theme import ACCENT, BLUE, GREEN

_ICON_CACHE: dict = {}


def icon(name: str, color: str = "#d8dde8", size: int = 18) -> QIcon:
    """Return a cached crisp 2x HiDPI vector QIcon for `name`."""
    key = (name, color, size)
    ic = _ICON_CACHE.get(key)
    if ic is not None:
        return ic
    dpr = 2
    px = size * dpr
    pm = QPixmap(px, px)
    pm.fill(Qt.GlobalColor.transparent)
    pm.setDevicePixelRatio(dpr)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    c = QColor(color)
    pen = QPen(c, 1.75, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    s = float(size)

    if name == "brand":
        # Stylized R9700 camera lens / studio emblem
        grad = QLinearGradient(0, 0, s, s)
        grad.setColorAt(0.0, QColor("#ff3a54"))
        grad.setColorAt(1.0, QColor("#b3142a"))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(grad)
        p.drawRoundedRect(QRectF(1, 1, s - 2, s - 2), 6, 6)
        p.setPen(QPen(QColor("#ffffff"), 1.6))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(s * 0.20, s * 0.27, s * 0.42, s * 0.46), 3, 3)
        tri = QPolygonF([QPointF(s * 0.65, s * 0.43), QPointF(s * 0.83, s * 0.31),
                         QPointF(s * 0.83, s * 0.69), QPointF(s * 0.65, s * 0.57)])
        p.setBrush(QColor("#ffffff"))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawPolygon(tri)
        p.setBrush(QColor("#22c55e"))
        p.drawEllipse(QPointF(s * 0.32, s * 0.40), s * 0.06, s * 0.06)
    elif name == "move":
        # Pointer cursor
        poly = QPolygonF([QPointF(s * 0.25, s * 0.16), QPointF(s * 0.25, s * 0.78),
                          QPointF(s * 0.43, s * 0.62), QPointF(s * 0.56, s * 0.84),
                          QPointF(s * 0.66, s * 0.79), QPointF(s * 0.53, s * 0.58),
                          QPointF(s * 0.76, s * 0.56)])
        p.setBrush(c)
        p.setPen(QPen(c, 1.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawPolygon(poly)
    elif name == "pen":
        p.drawLine(QPointF(s * 0.22, s * 0.78), QPointF(s * 0.72, s * 0.28))
        p.drawLine(QPointF(s * 0.62, s * 0.18), QPointF(s * 0.82, s * 0.38))
        p.drawLine(QPointF(s * 0.22, s * 0.78), QPointF(s * 0.18, s * 0.84))
        p.drawLine(QPointF(s * 0.18, s * 0.84), QPointF(s * 0.34, s * 0.78))
    elif name == "highlighter":
        pen2 = QPen(c, 3.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap)
        p.setPen(pen2)
        p.drawLine(QPointF(s * 0.22, s * 0.72), QPointF(s * 0.74, s * 0.24))
        p.setPen(QPen(QColor("#ffd400"), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(QPointF(s * 0.18, s * 0.84), QPointF(s * 0.78, s * 0.84))
    elif name == "arrow":
        p.drawLine(QPointF(s * 0.20, s * 0.80), QPointF(s * 0.78, s * 0.22))
        p.drawLine(QPointF(s * 0.45, s * 0.22), QPointF(s * 0.78, s * 0.22))
        p.drawLine(QPointF(s * 0.78, s * 0.55), QPointF(s * 0.78, s * 0.22))
    elif name == "line":
        p.drawLine(QPointF(s * 0.20, s * 0.80), QPointF(s * 0.80, s * 0.20))
    elif name == "rect":
        p.drawRoundedRect(QRectF(s * 0.18, s * 0.24, s * 0.64, s * 0.52), 2.0, 2.0)
    elif name == "ellipse":
        p.drawEllipse(QRectF(s * 0.18, s * 0.22, s * 0.64, s * 0.56))
    elif name == "text":
        f = QFont("Noto Sans")
        f.setPixelSize(int(s * 0.74))
        f.setWeight(QFont.Weight.Bold)
        p.setFont(f)
        p.drawText(QRectF(0, 0, s, s), Qt.AlignmentFlag.AlignCenter, "T")
    elif name == "step":
        p.drawEllipse(QRectF(s * 0.16, s * 0.16, s * 0.68, s * 0.68))
        f = QFont("Noto Sans")
        f.setPixelSize(int(s * 0.48))
        f.setWeight(QFont.Weight.Bold)
        p.setFont(f)
        p.drawText(QRectF(0, 0, s, s), Qt.AlignmentFlag.AlignCenter, "1")
    elif name == "laser":
        p.setPen(QPen(QColor("#ff3b4f"), 1.6))
        p.setBrush(QColor("#ff3b4f"))
        p.drawEllipse(QPointF(s * 0.5, s * 0.5), s * 0.18, s * 0.18)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for ang in range(0, 360, 45):
            rad = math.radians(ang)
            p.drawLine(QPointF(s * 0.5 + math.cos(rad) * s * 0.28, s * 0.5 + math.sin(rad) * s * 0.28),
                       QPointF(s * 0.5 + math.cos(rad) * s * 0.40, s * 0.5 + math.sin(rad) * s * 0.40))
    elif name == "spotlight":
        p.drawEllipse(QPointF(s * 0.5, s * 0.5), s * 0.26, s * 0.26)
        p.setPen(QPen(c, 1.3, Qt.PenStyle.DashLine))
        p.drawEllipse(QPointF(s * 0.5, s * 0.5), s * 0.40, s * 0.40)
    elif name == "magnifier":
        p.drawEllipse(QRectF(s * 0.18, s * 0.18, s * 0.48, s * 0.48))
        p.drawLine(QPointF(s * 0.59, s * 0.59), QPointF(s * 0.82, s * 0.82))
    elif name == "eraser":
        path = QPainterPath()
        path.moveTo(s * 0.36, s * 0.78)
        path.lineTo(s * 0.76, s * 0.38)
        path.lineTo(s * 0.56, s * 0.18)
        path.lineTo(s * 0.16, s * 0.58)
        path.closeSubpath()
        p.drawPath(path)
        p.drawLine(QPointF(s * 0.36, s * 0.78), QPointF(s * 0.78, s * 0.78))
    elif name == "undo":
        p.drawArc(QRectF(s * 0.22, s * 0.34, s * 0.58, s * 0.46), 0 * 16, 180 * 16)
        p.drawLine(QPointF(s * 0.22, s * 0.52), QPointF(s * 0.36, s * 0.36))
        p.drawLine(QPointF(s * 0.22, s * 0.52), QPointF(s * 0.38, s * 0.56))
    elif name == "redo":
        p.drawArc(QRectF(s * 0.20, s * 0.34, s * 0.58, s * 0.46), 0 * 16, 180 * 16)
        p.drawLine(QPointF(s * 0.78, s * 0.52), QPointF(s * 0.64, s * 0.36))
        p.drawLine(QPointF(s * 0.78, s * 0.52), QPointF(s * 0.62, s * 0.56))
    elif name == "trash":
        p.drawLine(QPointF(s * 0.22, s * 0.28), QPointF(s * 0.78, s * 0.28))
        p.drawLine(QPointF(s * 0.40, s * 0.18), QPointF(s * 0.60, s * 0.18))
        p.drawRoundedRect(QRectF(s * 0.28, s * 0.28, s * 0.44, s * 0.54), 2, 2)
        p.drawLine(QPointF(s * 0.43, s * 0.42), QPointF(s * 0.43, s * 0.70))
        p.drawLine(QPointF(s * 0.57, s * 0.42), QPointF(s * 0.57, s * 0.70))
    elif name == "broadcast":
        p.setBrush(c)
        p.drawEllipse(QPointF(s * 0.5, s * 0.5), s * 0.11, s * 0.11)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawArc(QRectF(s * 0.28, s * 0.28, s * 0.44, s * 0.44), -45 * 16, 90 * 16)
        p.drawArc(QRectF(s * 0.28, s * 0.28, s * 0.44, s * 0.44), 135 * 16, 90 * 16)
        p.drawArc(QRectF(s * 0.12, s * 0.12, s * 0.76, s * 0.76), -45 * 16, 90 * 16)
        p.drawArc(QRectF(s * 0.12, s * 0.12, s * 0.76, s * 0.76), 135 * 16, 90 * 16)
    elif name == "camera":
        p.drawRoundedRect(QRectF(s * 0.14, s * 0.28, s * 0.52, s * 0.44), 3, 3)
        p.drawPolygon(QPolygonF([QPointF(s * 0.68, s * 0.44), QPointF(s * 0.88, s * 0.30),
                                 QPointF(s * 0.88, s * 0.70), QPointF(s * 0.68, s * 0.56)]))
    elif name == "snapshot":
        p.drawRoundedRect(QRectF(s * 0.14, s * 0.28, s * 0.72, s * 0.52), 3, 3)
        p.drawLine(QPointF(s * 0.34, s * 0.28), QPointF(s * 0.40, s * 0.18))
        p.drawLine(QPointF(s * 0.40, s * 0.18), QPointF(s * 0.60, s * 0.18))
        p.drawLine(QPointF(s * 0.60, s * 0.18), QPointF(s * 0.66, s * 0.28))
        p.drawEllipse(QPointF(s * 0.50, s * 0.54), s * 0.15, s * 0.15)
    elif name == "vertical":
        p.drawRoundedRect(QRectF(s * 0.28, s * 0.12, s * 0.44, s * 0.76), 3, 3)
        p.drawLine(QPointF(s * 0.42, s * 0.78), QPointF(s * 0.58, s * 0.78))
    elif name == "hold":
        p.drawRoundedRect(QRectF(s * 0.24, s * 0.20, s * 0.18, s * 0.60), 2, 2)
        p.drawRoundedRect(QRectF(s * 0.58, s * 0.20, s * 0.18, s * 0.60), 2, 2)
    elif name == "split":
        p.drawRoundedRect(QRectF(s * 0.14, s * 0.20, s * 0.72, s * 0.60), 2.5, 2.5)
        p.drawLine(QPointF(s * 0.50, s * 0.12), QPointF(s * 0.50, s * 0.88))
    elif name == "grid":
        p.drawRoundedRect(QRectF(s * 0.16, s * 0.16, s * 0.68, s * 0.68), 2, 2)
        p.drawLine(QPointF(s * 0.39, s * 0.16), QPointF(s * 0.39, s * 0.84))
        p.drawLine(QPointF(s * 0.61, s * 0.16), QPointF(s * 0.61, s * 0.84))
        p.drawLine(QPointF(s * 0.16, s * 0.39), QPointF(s * 0.84, s * 0.39))
        p.drawLine(QPointF(s * 0.16, s * 0.61), QPointF(s * 0.84, s * 0.61))
    elif name == "lower_third":
        p.drawRoundedRect(QRectF(s * 0.14, s * 0.20, s * 0.72, s * 0.60), 2.5, 2.5)
        p.setBrush(QColor(ACCENT))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(s * 0.22, s * 0.54, s * 0.46, s * 0.16), 2, 2)
    elif name == "folder":
        path = QPainterPath()
        path.moveTo(s * 0.16, s * 0.28)
        path.lineTo(s * 0.42, s * 0.28)
        path.lineTo(s * 0.50, s * 0.36)
        path.lineTo(s * 0.84, s * 0.36)
        path.lineTo(s * 0.84, s * 0.76)
        path.lineTo(s * 0.16, s * 0.76)
        path.closeSubpath()
        p.drawPath(path)
    elif name == "refresh":
        p.drawArc(QRectF(s * 0.18, s * 0.18, s * 0.64, s * 0.64), 30 * 16, 290 * 16)
        p.drawLine(QPointF(s * 0.76, s * 0.18), QPointF(s * 0.76, s * 0.36))
        p.drawLine(QPointF(s * 0.76, s * 0.36), QPointF(s * 0.58, s * 0.36))
    elif name == "help":
        p.drawEllipse(QRectF(s * 0.14, s * 0.14, s * 0.72, s * 0.72))
        f = QFont("Noto Sans")
        f.setPixelSize(int(s * 0.54))
        f.setWeight(QFont.Weight.Bold)
        p.setFont(f)
        p.drawText(QRectF(0, 0, s, s), Qt.AlignmentFlag.AlignCenter, "?")
    elif name == "mic":
        p.drawRoundedRect(QRectF(s * 0.36, s * 0.16, s * 0.28, s * 0.42), s * 0.14, s * 0.14)
        p.drawArc(QRectF(s * 0.24, s * 0.32, s * 0.52, s * 0.40), 180 * 16, 180 * 16)
        p.drawLine(QPointF(s * 0.50, s * 0.72), QPointF(s * 0.50, s * 0.86))
        p.drawLine(QPointF(s * 0.34, s * 0.86), QPointF(s * 0.66, s * 0.86))
    elif name == "rec_dot":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(c)
        p.drawEllipse(QPointF(s * 0.5, s * 0.5), s * 0.26, s * 0.26)
    elif name == "stop_sq":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(c)
        p.drawRoundedRect(QRectF(s * 0.24, s * 0.24, s * 0.52, s * 0.52), 2.5, 2.5)
    elif name == "plus":
        p.drawLine(QPointF(s * 0.50, s * 0.22), QPointF(s * 0.50, s * 0.78))
        p.drawLine(QPointF(s * 0.22, s * 0.50), QPointF(s * 0.78, s * 0.50))
    elif name == "scene":
        p.drawRoundedRect(QRectF(s * 0.16, s * 0.16, s * 0.30, s * 0.30), 2, 2)
        p.drawRoundedRect(QRectF(s * 0.54, s * 0.16, s * 0.30, s * 0.30), 2, 2)
        p.drawRoundedRect(QRectF(s * 0.16, s * 0.54, s * 0.30, s * 0.30), 2, 2)
        p.drawRoundedRect(QRectF(s * 0.54, s * 0.54, s * 0.30, s * 0.30), 2, 2)

    p.end()
    ic = QIcon(pm)
    _ICON_CACHE[key] = ic
    return ic


def tile_pixmap(kind: str, w: int = 192, h: int = 108, color=(0.12, 0.12, 0.14)) -> QPixmap:
    """Modern commercial studio thumbnail tile for built-in modes."""
    pm = QPixmap(w, h)
    pm.fill(QColor("#181b24"))
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)

    clip = QPainterPath()
    clip.addRoundedRect(QRectF(0, 0, w, h), 8, 8)
    p.setClipPath(clip)

    if kind == "green":
        grad = QLinearGradient(0, 0, w, h)
        grad.setColorAt(0.0, QColor("#00c44d"))
        grad.setColorAt(1.0, QColor("#008f36"))
        p.fillRect(0, 0, w, h, grad)
        # Subtle chroma tracking crosses
        p.setPen(QPen(QColor(255, 255, 255, 55), 1.5))
        for cx, cy in ((26, 24), (w - 26, 24), (26, h - 22), (w - 26, h - 22)):
            p.drawLine(cx - 5, cy, cx + 5, cy)
            p.drawLine(cx, cy - 5, cx, cy + 5)
    elif kind == "blue":
        grad = QLinearGradient(0, 0, w, h)
        grad.setColorAt(0.0, QColor("#1159d6"))
        grad.setColorAt(1.0, QColor("#003b9e"))
        p.fillRect(0, 0, w, h, grad)
        p.setPen(QPen(QColor(255, 255, 255, 50), 1.5))
        for cx, cy in ((26, 24), (w - 26, 24), (26, h - 22), (w - 26, h - 22)):
            p.drawLine(cx - 5, cy, cx + 5, cy)
            p.drawLine(cx, cy - 5, cx, cy + 5)
    elif kind == "remove":
        base = QColor.fromRgbF(*color)
        p.fillRect(0, 0, w, h, base)
        grad = QRadialGradient(w * 0.5, h * 0.35, w * 0.7)
        grad.setColorAt(0.0, QColor(255, 255, 255, 24))
        grad.setColorAt(1.0, QColor(0, 0, 0, 50))
        p.fillRect(0, 0, w, h, grad)
    elif kind == "transparent":
        sq = 12
        for y in range(0, h, sq):
            for x in range(0, w, sq):
                p.fillRect(x, y, sq, sq, QColor("#2a2e3d") if (x // sq + y // sq) % 2 else QColor("#1b1e29"))
        p.setPen(QColor("#8e98b5"))
        f = QFont("Noto Sans")
        f.setPixelSize(10)
        f.setWeight(QFont.Weight.Bold)
        p.setFont(f)
        p.drawText(QRect(8, 6, w - 16, 16), Qt.AlignmentFlag.AlignRight, "RGBA")
    elif kind == "matte":
        p.fillRect(0, 0, w, h, QColor("#090a0d"))
        p.setPen(QColor("#7d869e"))
        f = QFont("Noto Sans")
        f.setPixelSize(10)
        f.setWeight(QFont.Weight.Bold)
        p.setFont(f)
        p.drawText(QRect(8, 6, w - 16, 16), Qt.AlignmentFlag.AlignRight, "ALPHA")
    elif kind in ("screen", "window"):
        grad = QLinearGradient(0, 0, w, h)
        grad.setColorAt(0.0, QColor("#222838"))
        grad.setColorAt(1.0, QColor("#141824"))
        p.fillRect(0, 0, w, h, grad)
        # Sleek mockup desktop window
        win = QRectF(14, 12, w - 28, h - 24) if kind == "window" else QRectF(6, 6, w - 12, h - 12)
        p.setBrush(QColor("#2c3448"))
        p.setPen(QPen(QColor(BLUE if kind == "window" else "#485270"), 2))
        p.drawRoundedRect(win, 6, 6)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#1e2332"))
        p.drawRoundedRect(QRectF(win.x() + 1, win.y() + 1, win.width() - 2, 16), 5, 5)
        for i, dc in enumerate(("#e62942", "#f59e0b", GREEN)):
            p.setBrush(QColor(dc))
            p.drawEllipse(QPointF(win.x() + 10 + i * 9, win.y() + 9), 2.5, 2.5)
        # Code / slide bars
        p.setBrush(QColor("#4a5574"))
        for i, ln in enumerate((0.55, 0.72, 0.44, 0.60)):
            p.drawRoundedRect(QRectF(win.x() + 12, win.y() + 26 + i * 12, (win.width() - 24) * ln, 5), 2, 2)
    elif kind == "blur":
        grad = QLinearGradient(0, 0, w, h)
        grad.setColorAt(0.0, QColor("#1f2436"))
        grad.setColorAt(1.0, QColor("#121520"))
        p.fillRect(0, 0, w, h, grad)
        p.setPen(Qt.PenStyle.NoPen)
        bokeh = [(34, 30, 44, QColor(230, 41, 66, 75)), (148, 28, 52, QColor(59, 130, 246, 80)),
                 (70, 74, 48, QColor(168, 85, 247, 65)), (158, 82, 42, QColor(245, 158, 11, 65)),
                 (18, 86, 36, QColor(34, 197, 94, 55))]
        for bx, by, br, bc in bokeh:
            rg = QRadialGradient(bx, by, br / 2)
            rg.setColorAt(0.0, bc)
            rg.setColorAt(1.0, QColor(bc.red(), bc.green(), bc.blue(), 0))
            p.setBrush(rg)
            p.drawEllipse(QPointF(bx, by), br / 2, br / 2)
    else:  # "off" raw camera
        grad = QLinearGradient(0, 0, w, h)
        grad.setColorAt(0.0, QColor("#1c202c"))
        grad.setColorAt(1.0, QColor("#12151e"))
        p.fillRect(0, 0, w, h, grad)
        p.setPen(QPen(QColor("#69738f"), 2.2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(w * 0.30, h * 0.32, w * 0.28, h * 0.36), 6, 6)
        p.drawPolygon(QPolygonF([QPointF(w * 0.60, h * 0.45), QPointF(w * 0.72, h * 0.34),
                                 QPointF(w * 0.72, h * 0.66), QPointF(w * 0.60, h * 0.55)]))

    # Crisp person silhouette for keyed modes
    if kind not in ("off", "screen", "window"):
        p.setPen(Qt.PenStyle.NoPen)
        # Subtle shadow behind silhouette
        p.setBrush(QColor(0, 0, 0, 65))
        p.drawEllipse(QPointF(w / 2, 41), 16, 16)
        p.drawRoundedRect(QRectF(w / 2 - 34, 62, 68, 52), 26, 26)
        # Foreground silhouette
        p.setBrush(QColor(255, 255, 255, 235 if kind == "matte" else 220))
        p.drawEllipse(QPointF(w / 2, 39), 15, 15)
        p.drawRoundedRect(QRectF(w / 2 - 33, 60, 66, 52), 26, 26)
    elif kind in ("screen", "window"):
        # Cameo person badge in lower-right
        p.setBrush(QColor(ACCENT))
        p.setPen(QPen(QColor("#ffffff"), 2))
        p.drawEllipse(QPointF(w - 28, h - 26), 16, 16)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#ffffff"))
        p.drawEllipse(QPointF(w - 28, h - 30), 5, 5)
        p.drawRoundedRect(QRectF(w - 37, h - 23, 18, 11), 5, 5)

    p.end()
    return pm
