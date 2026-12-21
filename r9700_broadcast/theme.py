"""Commercial broadcast studio theme tokens and Qt stylesheet."""
from __future__ import annotations

ACCENT = "#e62942"
ACCENT_HOVER = "#f43d56"
ACCENT_SOFT = "rgba(230, 41, 66, 0.16)"
GREEN = "#22c55e"
GREEN_SOFT = "rgba(34, 197, 94, 0.15)"
AMBER = "#f59e0b"
AMBER_SOFT = "rgba(245, 158, 11, 0.16)"
BLUE = "#3b82f6"
BLUE_SOFT = "rgba(59, 130, 246, 0.16)"

BG_ROOT = "#0b0c10"
BG_PANEL = "#12141b"
BG_CARD = "#161923"
BG_CONTROL = "#1c202c"
BG_HOVER = "#242938"
BORDER = "#232838"
BORDER_STRONG = "#32394f"
TEXT_PRIMARY = "#eef0f6"
TEXT_SECONDARY = "#9aa3ba"
TEXT_MUTED = "#6d7690"

STYLE = f"""
/* Base */
QMainWindow, QDialog, QWidget#studioRoot {{
    background-color: {BG_ROOT};
    color: {TEXT_PRIMARY};
}}
QWidget {{
    background: transparent;
    color: {TEXT_PRIMARY};
    font-size: 12.5px;
}}
QScrollArea, QScrollArea > QWidget > QWidget {{
    background: transparent;
}}
QToolTip {{
    background: #1b1f2b;
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_STRONG};
    border-radius: 6px;
    padding: 6px 9px;
    font-size: 12px;
}}
QMenu {{
    background: #171a24;
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_STRONG};
    border-radius: 8px;
    padding: 4px;
}}
QMenu::item {{
    padding: 6px 20px 6px 12px;
    border-radius: 5px;
}}
QMenu::item:selected {{
    background: {BG_HOVER};
    color: #ffffff;
}}
QMenu::separator {{
    height: 1px;
    background: {BORDER};
    margin: 4px 8px;
}}

/* Elevated Studio Surfaces */
QFrame#topbar {{
    background: {BG_PANEL};
    border: 1px solid {BORDER};
    border-radius: 10px;
}}
QFrame#drawbar, QFrame#strip, QFrame#vpanel, QFrame#telemetry {{
    background: {BG_PANEL};
    border: 1px solid {BORDER};
    border-radius: 10px;
}}
QFrame#viewportFrame {{
    background: #07080b;
    border: 1px solid {BORDER};
    border-radius: 10px;
}}
QFrame#inspectorPane {{
    background: {BG_PANEL};
    border: 1px solid {BORDER};
    border-radius: 10px;
}}
QFrame#card {{
    background: {BG_CARD};
    border: 1px solid {BORDER};
    border-radius: 9px;
}}
QFrame#divider {{
    background: {BORDER};
    max-width: 1px;
    min-width: 1px;
}}
QFrame#hdivider {{
    background: {BORDER};
    max-height: 1px;
    min-height: 1px;
}}

/* Typography */
QLabel#brandTitle {{
    color: #ffffff;
    font-size: 13.5px;
    font-weight: 700;
    letter-spacing: 0.3px;
}}
QLabel#brandSub {{
    color: {ACCENT};
    font-size: 9.5px;
    font-weight: 700;
    letter-spacing: 1.4px;
}}
QLabel#cardTitle {{
    color: {TEXT_PRIMARY};
    font-size: 11.5px;
    font-weight: 700;
    letter-spacing: 0.6px;
}}
QLabel#sectionLabel {{
    color: {TEXT_SECONDARY};
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.5px;
}}
QLabel#hint {{
    color: {TEXT_MUTED};
    font-size: 11px;
    line-height: 1.35;
}}
QLabel#valPill {{
    background: #101218;
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER};
    border-radius: 5px;
    padding: 2px 6px;
    font-family: "JetBrains Mono", "Fira Code", monospace;
    font-size: 11px;
}}
QLabel#recTimer {{
    color: #ff6b7d;
    font-family: "JetBrains Mono", "Fira Code", monospace;
    font-size: 12px;
    font-weight: 700;
    padding: 0 4px;
}}
QLabel#status {{
    color: {TEXT_SECONDARY};
    font-family: "JetBrains Mono", "Fira Code", monospace;
    font-size: 11px;
}}
QLabel#errorBanner {{
    background: rgba(230, 41, 66, 0.14);
    color: #ff8e9c;
    border: 1px solid rgba(230, 41, 66, 0.38);
    border-radius: 7px;
    padding: 5px 10px;
    font-size: 12px;
}}
QLabel#infoBanner {{
    background: rgba(59, 130, 246, 0.14);
    color: #93c5fd;
    border: 1px solid rgba(59, 130, 246, 0.35);
    border-radius: 7px;
    padding: 5px 10px;
    font-size: 12px;
}}

/* Buttons */
QPushButton {{
    background: {BG_CONTROL};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_STRONG};
    border-radius: 7px;
    padding: 5px 11px;
    font-weight: 500;
}}
QPushButton:hover {{
    background: {BG_HOVER};
    border-color: #444d69;
}}
QPushButton:pressed {{
    background: #181b25;
}}
QPushButton:checked {{
    background: {ACCENT};
    border-color: {ACCENT_HOVER};
    color: #ffffff;
    font-weight: 600;
}}
QPushButton:disabled {{
    background: #151821;
    border-color: #1e2230;
    color: #50576d;
}}

/* Broadcast Live Output Buttons */
QPushButton#live {{
    background: #191d28;
    border: 1px solid {BORDER_STRONG};
    border-radius: 7px;
    padding: 6px 12px;
    font-weight: 600;
}}
QPushButton#live:hover {{
    background: #232838;
    border-color: #4c5675;
}}
QPushButton#live:checked {{
    background: rgba(230, 41, 66, 0.22);
    border: 1px solid {ACCENT};
    color: #ffffff;
}}
QPushButton#recBtn {{
    background: #191d28;
    border: 1px solid {BORDER_STRONG};
    border-radius: 7px;
    padding: 6px 13px;
    font-weight: 700;
}}
QPushButton#recBtn:hover {{
    background: #261b22;
    border-color: {ACCENT};
}}
QPushButton#recBtn:checked {{
    background: {ACCENT};
    border: 1px solid #ff5c72;
    color: #ffffff;
}}
QPushButton#holdBtn {{
    background: #191d28;
    border: 1px solid {BORDER_STRONG};
    border-radius: 7px;
    padding: 6px 10px;
    font-weight: 600;
}}
QPushButton#holdBtn:hover {{
    background: #26221a;
    border-color: {AMBER};
}}
QPushButton#holdBtn:checked {{
    background: rgba(245, 158, 11, 0.22);
    border: 1px solid {AMBER};
    color: #fde68a;
}}
QPushButton#primary {{
    background: {ACCENT};
    border: 1px solid {ACCENT_HOVER};
    color: #ffffff;
    font-weight: 600;
    padding: 6px 14px;
}}
QPushButton#primary:hover {{
    background: {ACCENT_HOVER};
}}
QPushButton#ghost {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 4px 7px;
    color: {TEXT_SECONDARY};
}}
QPushButton#ghost:hover {{
    background: {BG_HOVER};
    color: #ffffff;
}}
QPushButton#ghost:checked {{
    background: rgba(230, 41, 66, 0.20);
    border: 1px solid {ACCENT};
    color: #ffffff;
}}
QPushButton#toolBtn {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 4px;
    min-width: 28px;
    min-height: 28px;
}}
QPushButton#toolBtn:hover {{
    background: {BG_HOVER};
    border-color: {BORDER_STRONG};
}}
QPushButton#toolBtn:checked {{
    background: {ACCENT};
    border-color: {ACCENT_HOVER};
}}
QPushButton#segBtn {{
    background: #151822;
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 4px 9px;
    font-size: 11.5px;
    font-weight: 500;
    color: {TEXT_SECONDARY};
}}
QPushButton#segBtn:hover {{
    background: {BG_HOVER};
    color: #ffffff;
}}
QPushButton#segBtn:checked {{
    background: #262c3d;
    border-color: {ACCENT};
    color: #ffffff;
    font-weight: 600;
}}
QPushButton#sceneChip {{
    background: #171b25;
    border: 1px solid {BORDER_STRONG};
    border-radius: 7px;
    padding: 4px 10px;
    font-size: 11.5px;
    color: {TEXT_PRIMARY};
}}
QPushButton#sceneChip:hover {{
    background: #222737;
    border-color: {ACCENT};
}}
QPushButton#sceneChip:checked {{
    background: rgba(230, 41, 66, 0.20);
    border-color: {ACCENT};
    color: #ffffff;
    font-weight: 600;
}}

/* Inputs & Combos */
QComboBox, QLineEdit, QPlainTextEdit {{
    background: {BG_CONTROL};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_STRONG};
    border-radius: 7px;
    padding: 4px 9px;
    min-height: 24px;
    selection-background-color: {ACCENT};
}}
QComboBox:hover, QLineEdit:hover, QPlainTextEdit:hover {{
    border-color: #46506e;
}}
QComboBox:focus, QLineEdit:focus, QPlainTextEdit:focus {{
    border-color: #525d80;
}}
QLineEdit:focus, QPlainTextEdit:focus {{
    border-color: {ACCENT};
}}
QComboBox::drop-down {{
    border: none;
    width: 22px;
    subcontrol-origin: padding;
    subcontrol-position: top right;
}}
QComboBox::down-arrow {{
    width: 0px;
    height: 0px;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid {TEXT_SECONDARY};
    margin-right: 6px;
}}
QComboBox::down-arrow:hover {{
    border-top-color: #ffffff;
}}
QComboBox QAbstractItemView {{
    background: #171a24;
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_STRONG};
    border-radius: 6px;
    selection-background-color: rgba(230, 41, 66, 0.28);
    selection-color: #ffffff;
    outline: 0;
    padding: 3px;
}}

/* Sliders */
QSlider::groove:horizontal {{
    height: 4px;
    background: #282e40;
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #a61b30, stop:1 {ACCENT});
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: #f4f6fb;
    border: 2px solid {ACCENT};
    width: 12px;
    height: 12px;
    margin: -6px 0;
    border-radius: 8px;
}}
QSlider::handle:horizontal:hover {{
    background: #ffffff;
    border-color: #ff5c72;
}}
QSlider::handle:horizontal:disabled {{
    background: #444b60;
    border-color: #2f3547;
}}

/* Checkboxes */
QCheckBox {{
    spacing: 8px;
    color: {TEXT_PRIMARY};
}}
QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border: 1.5px solid #48506b;
    border-radius: 4px;
    background: #161923;
}}
QCheckBox::indicator:hover {{
    border-color: {ACCENT};
}}
QCheckBox::indicator:checked {{
    background: {ACCENT};
    border-color: {ACCENT_HOVER};
}}

/* Inspector Tabs */
QTabWidget::pane {{
    border: none;
    background: transparent;
    margin-top: 2px;
}}
QTabBar {{
    background: #0f1117;
    border-bottom: 1px solid {BORDER};
}}
QTabBar::tab {{
    background: transparent;
    color: {TEXT_SECONDARY};
    padding: 9px 7px 8px 7px;
    margin: 0px 1px;
    border: none;
    border-bottom: 2px solid transparent;
    font-size: 11.5px;
    font-weight: 600;
}}
QTabBar::tab:hover {{
    color: #ffffff;
    background: rgba(255, 255, 255, 0.03);
}}
QTabBar::tab:selected {{
    color: #ffffff;
    border-bottom: 2px solid {ACCENT};
    background: rgba(230, 41, 66, 0.07);
}}

/* Background Tile Strip */
QListWidget {{
    background: transparent;
    border: none;
    outline: 0;
}}
QListWidget::item {{
    background: #161923;
    border: 1.5px solid {BORDER};
    border-radius: 8px;
    padding: 4px;
    margin: 2px;
    color: {TEXT_SECONDARY};
    font-size: 11px;
    font-weight: 500;
}}
QListWidget::item:hover {{
    background: #1d2230;
    border-color: #3d4661;
    color: #ffffff;
}}
QListWidget::item:selected {{
    background: rgba(230, 41, 66, 0.16);
    border: 2px solid {ACCENT};
    color: #ffffff;
    font-weight: 600;
}}

/* Scrollbars */
QScrollArea {{
    border: none;
    background: transparent;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 7px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: #2b3144;
    border-radius: 3px;
    min-height: 28px;
}}
QScrollBar::handle:vertical:hover {{
    background: #424b68;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: none;
    height: 0px;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 7px;
    margin: 2px;
}}
QScrollBar::handle:horizontal {{
    background: #2b3144;
    border-radius: 3px;
    min-width: 28px;
}}
QScrollBar::handle:horizontal:hover {{
    background: #424b68;
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    background: none;
    width: 0px;
}}
"""
