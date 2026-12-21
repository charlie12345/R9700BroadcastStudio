"""Broadcast overlays: lower-third name/title banners and privacy hold slates.

Rendered with QPainter into cached premultiplied BGRA layers and uploaded to the GPU only when
text, style, or frame size changes — zero per-frame CPU overhead at 60/100/120 fps.
"""
from __future__ import annotations

import numpy as np
import torch
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import (QBrush, QColor, QFont, QFontMetricsF, QImage, QLinearGradient, QPainter,
                         QPainterPath, QPen, QRadialGradient)

LOWER_THIRD_STYLES = {
    "broadcast": "Broadcast Accent",
    "minimal": "Minimal Line",
    "glass": "Glass Pill",
    "card": "Studio Card",
}
LOWER_THIRD_POSITIONS = {
    "left": "Bottom Left",
    "center": "Bottom Center",
    "right": "Bottom Right",
}


def render_lower_third(W: int, H: int, name: str, subtitle: str = "", style: str = "broadcast",
                       pos: str = "left", accent: str = "#e62942") -> np.ndarray | None:
    """Return premultiplied BGRA uint8 (H, W, 4) for the lower third, or None if empty."""
    name = (name or "").strip()
    subtitle = (subtitle or "").strip()
    if not name and not subtitle:
        return None
    img = QImage(W, H, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing)

    s = H / 1080.0
    name_font = QFont("Noto Sans")
    name_font.setPixelSize(max(14, int(round(36 * s))))
    name_font.setWeight(QFont.Weight.Bold)
    sub_font = QFont("Noto Sans")
    sub_font.setPixelSize(max(11, int(round(21 * s))))
    sub_font.setWeight(QFont.Weight.Medium)

    fm_n = QFontMetricsF(name_font)
    fm_s = QFontMetricsF(sub_font)
    nw = fm_n.horizontalAdvance(name) if name else 0.0
    sw = fm_s.horizontalAdvance(subtitle) if subtitle else 0.0
    text_w = max(nw, sw)
    pad_x = 28 * s
    pad_y = 18 * s
    bar_w = 7 * s
    gap = 6 * s if (name and subtitle) else 0.0
    nh = fm_n.height() if name else 0.0
    sh = fm_s.height() if subtitle else 0.0
    box_w = min(W * 0.72, text_w + pad_x * 2 + (bar_w + 14 * s if style in ("broadcast", "card") else 0))
    box_h = nh + sh + gap + pad_y * 2

    margin_x = 56 * s
    margin_y = 64 * s
    if pos == "center":
        x0 = (W - box_w) / 2
    elif pos == "right":
        x0 = W - margin_x - box_w
    else:
        x0 = margin_x
    y0 = H - margin_y - box_h

    acc = QColor(accent)
    rect = QRectF(x0, y0, box_w, box_h)

    if style == "broadcast":
        # Soft drop shadow
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 95))
        p.drawRoundedRect(rect.translated(0, 6 * s), 10 * s, 10 * s)
        # Sleek dark gradient body
        grad = QLinearGradient(rect.topLeft(), rect.bottomRight())
        grad.setColorAt(0.0, QColor(18, 20, 28, 232))
        grad.setColorAt(1.0, QColor(12, 13, 18, 218))
        p.setBrush(grad)
        p.setPen(QPen(QColor(255, 255, 255, 28), max(1.0, 1.2 * s)))
        p.drawRoundedRect(rect, 10 * s, 10 * s)
        # Left crimson broadcast bar
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(acc)
        p.drawRoundedRect(QRectF(x0 + 10 * s, y0 + 12 * s, bar_w, box_h - 24 * s), bar_w / 2, bar_w / 2)
        tx = x0 + 10 * s + bar_w + 18 * s
    elif style == "minimal":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(10, 11, 15, 165))
        p.drawRoundedRect(rect, 4 * s, 4 * s)
        # Crisp bottom accent underline
        p.setBrush(acc)
        p.drawRect(QRectF(x0, y0 + box_h - 4 * s, box_w, 4 * s))
        tx = x0 + pad_x
    elif style == "glass":
        r_pill = min(box_h / 2, 28 * s)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 80))
        p.drawRoundedRect(rect.translated(0, 5 * s), r_pill, r_pill)
        grad = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        grad.setColorAt(0.0, QColor(36, 40, 52, 210))
        grad.setColorAt(1.0, QColor(18, 20, 27, 215))
        p.setBrush(grad)
        p.setPen(QPen(QColor(255, 255, 255, 48), max(1.0, 1.5 * s)))
        p.drawRoundedRect(rect, r_pill, r_pill)
        # Accent dot
        dot = 10 * s
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(acc)
        p.drawEllipse(QPointF(x0 + pad_x * 0.72, y0 + box_h / 2), dot / 2, dot / 2)
        tx = x0 + pad_x + 12 * s
    else:  # "card"
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 110))
        p.drawRoundedRect(rect.translated(0, 7 * s), 12 * s, 12 * s)
        p.setBrush(QColor(246, 247, 250, 242))
        p.drawRoundedRect(rect, 12 * s, 12 * s)
        p.setBrush(acc)
        path = QPainterPath()
        path.addRoundedRect(QRectF(x0, y0, bar_w + 4 * s, box_h), 6 * s, 6 * s)
        p.drawPath(path)
        tx = x0 + bar_w + 22 * s

    light_card = style == "card"
    ty = y0 + pad_y
    if name:
        p.setFont(name_font)
        p.setPen(QColor("#11131a") if light_card else QColor("#f7f8fc"))
        p.drawText(QRectF(tx, ty, box_w - (tx - x0) - pad_x * 0.5, nh + 4 * s),
                   Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, name)
        ty += nh + gap
    if subtitle:
        p.setFont(sub_font)
        p.setPen(QColor("#4a4f61") if light_card else QColor("#b4b9cc"))
        p.drawText(QRectF(tx, ty, box_w - (tx - x0) - pad_x * 0.5, sh + 4 * s),
                   Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, subtitle)
    p.end()
    arr = np.frombuffer(img.bits().asarray(H * img.bytesPerLine()), np.uint8)
    return arr.reshape(H, img.bytesPerLine() // 4, 4)[:, :W].copy()


def render_privacy_slate(W: int, H: int, text: str = "Be Right Back") -> np.ndarray:
    """Render a polished studio privacy slate as RGB uint8 (H, W, 3)."""
    img = QImage(W, H, QImage.Format.Format_RGB32)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing)

    grad = QRadialGradient(W * 0.5, H * 0.44, max(W, H) * 0.65)
    grad.setColorAt(0.0, QColor("#1c1f2b"))
    grad.setColorAt(0.6, QColor("#11131a"))
    grad.setColorAt(1.0, QColor("#090a0e"))
    p.fillRect(0, 0, W, H, QBrush(grad))

    s = H / 1080.0
    # Subtle studio technical grid
    p.setPen(QPen(QColor(255, 255, 255, 9), 1))
    step = max(24, int(round(64 * s)))
    for x in range(0, W, step):
        p.drawLine(x, 0, x, H)
    for y in range(0, H, step):
        p.drawLine(0, y, W, y)

    # Center studio badge
    card_w, card_h = min(W * 0.62, 680 * s), 210 * s
    cx, cy = (W - card_w) / 2, (H - card_h) / 2
    card = QRectF(cx, cy, card_w, card_h)
    p.setBrush(QColor(18, 20, 28, 210))
    p.setPen(QPen(QColor(255, 255, 255, 26), max(1.0, 1.5 * s)))
    p.drawRoundedRect(card, 18 * s, 18 * s)

    # Crimson status accent bar at top of card
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#e62942"))
    p.drawRoundedRect(QRectF(cx + card_w * 0.36, cy + 26 * s, card_w * 0.28, 5 * s), 2.5 * s, 2.5 * s)

    title_font = QFont("Noto Sans")
    title_font.setPixelSize(max(18, int(round(52 * s))))
    title_font.setWeight(QFont.Weight.Bold)
    p.setFont(title_font)
    p.setPen(QColor("#f5f7fc"))
    p.drawText(QRectF(cx + 24 * s, cy + 52 * s, card_w - 48 * s, 82 * s),
               Qt.AlignmentFlag.AlignCenter, (text or "Be Right Back").strip())

    sub_font = QFont("Noto Sans")
    sub_font.setPixelSize(max(11, int(round(19 * s))))
    p.setFont(sub_font)
    p.setPen(QColor("#8e95ad"))
    p.drawText(QRectF(cx + 24 * s, cy + 136 * s, card_w - 48 * s, 42 * s),
               Qt.AlignmentFlag.AlignCenter, "R9700 BROADCAST STUDIO  ·  CAMERA ON HOLD")
    p.end()

    arr = np.frombuffer(img.bits().asarray(H * img.bytesPerLine()), np.uint8)
    bgra = arr.reshape(H, img.bytesPerLine() // 4, 4)[:, :W]
    return np.ascontiguousarray(bgra[..., 2::-1])  # RGB


class OverlayCache:
    """GPU-side cache for lower-third and privacy-slate tensors; regenerates only on change."""

    def __init__(self):
        self._lt_key = None
        self._lt_gpu = None
        self._slate_key = None
        self._slate_gpu = None

    def lower_third(self, H: int, W: int, device, enabled: bool, name: str, subtitle: str,
                    style: str, pos: str):
        if not enabled or (not (name or "").strip() and not (subtitle or "").strip()):
            return None
        key = (H, W, str(device), name, subtitle, style, pos)
        if key != self._lt_key:
            bgra = render_lower_third(W, H, name, subtitle, style, pos)
            if bgra is None:
                self._lt_key, self._lt_gpu = key, None
            else:
                t = torch.from_numpy(bgra).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                self._lt_key = key
                self._lt_gpu = (t[:, [2, 1, 0]], t[:, 3:4])   # premultiplied RGB, alpha
        return self._lt_gpu

    def privacy_slate(self, H: int, W: int, device, text: str) -> torch.Tensor:
        key = (H, W, str(device), text)
        if key != self._slate_key or self._slate_gpu is None:
            rgb = render_privacy_slate(W, H, text)
            self._slate_key = key
            self._slate_gpu = torch.from_numpy(rgb).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        return self._slate_gpu
