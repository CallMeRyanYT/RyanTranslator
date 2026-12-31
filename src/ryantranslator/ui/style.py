"""Shared iconography and colors for the dashboard."""

import sys
from pathlib import Path

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

ASSETS = (
    Path(sys._MEIPASS) if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[3]
) / "assets"

_PATHS = {
    "mic": "M8 5a4 4 0 0 1 8 0v7a4 4 0 0 1-8 0ZM4 11a8 8 0 0 0 16 0M12 19v4M8 23h8",
    "feed": "M2 10v4m5-9v14m5-17v20m5-15v10m5-7v4",
    "audio": "M4 4v4m0 4v8M2 9h4v3H2zM12 4v10m0 4v2m-2-6h4v4h-4zm10-10v3m0 4v9m-2-13h4v4h-4z",
    "overlay": "M2 4h20v15H2zM6 12h3m3 0h6M6 15h7m3 0h2",
    "keys": "M2 5h20v14H2zM5 9h.2M9 9h.2M13 9h.2M17 9h.2M5 12h.2M9 12h.2M13 12h.2M17 12h.2M8 15h8",
    "unlock": "M5 10h14v11H5zM7 10V7a5 5 0 0 1 10 0M12 14v3",
    "lock": "M5 10h14v11H5zM7 10V7a5 5 0 0 1 10 0v3M12 14v3",
    "export": "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
    "trash": "M3 6h18M9 3h6M6 6l1 15h10l1-15m-8 4v7m4-7v7",
    "copy": "M8 8h12v13H8zM4 16V3h12",
    "play": "M6 4l13 8-13 8Z",
    "stop": "M5 5h14v14H5z",
    "pause": "M7 5h3v14H7zM15 5h3v14h-3z",
    "reload": "M21 4v6h-6m5-1a8.5 8.5 0 1 0 0 7",
    "text": "M4 4h16v13H9l-5 4ZM8 9h8m-8 4h5",
    "eye": "M2 12Q12-4 22 12Q12 28 2 12ZM9 12a3 3 0 1 1 6 0a3 3 0 1 1-6 0",
    "chip": "M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3M19 9h3m-3 6h3",
}


def icon(name, color="#DCDCE5"):
    fill = color if name in {"play", "stop", "pause"} else "none"
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        f'<path stroke="{color}" stroke-width="1.8" stroke-linecap="round" '
        f'stroke-linejoin="round" fill="{fill}" d="{_PATHS[name]}"/></svg>'
    )
    pix = QPixmap(64, 64)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    QSvgRenderer(QByteArray(svg.encode())).render(painter)
    painter.end()
    return QIcon(pix)


STYLE = """
QWidget { font-family: 'Segoe UI'; font-size: 14px; color: #F6F6FA; }
QWidget#root, QScrollArea, QScrollArea > QWidget > QWidget { background: #0B0B0E; }
QWidget#card, QFrame#card { background: #141419; border: 1px solid #27272F; border-radius: 14px; }
QLabel { background: transparent; }
QLineEdit, QTableWidget { background: #0E0E13; color: #F2F2F8; border: 1px solid #32323F; border-radius: 7px; padding: 8px; selection-background-color: #803247; }
QLineEdit:focus { border-color:#E11D48; }
QTableWidget::item { padding: 4px 12px; border-bottom:1px solid #202028; }
QHeaderView::section { background:#202028; padding: 7px 12px; color:#D9D9E6; border:none; }
QPushButton#switch { padding: 11px 15px; font-weight:650; border-radius:10px; }
QPushButton#switch:checked { background:#E11D48; border-color:#FC476B; color:white; }
QPushButton#switch:checked:hover { background:#F02B56; }
QLabel#brand { font-size: 23px; font-weight: 700; letter-spacing: -0.6px; }
QLabel#title { font-size: 17px; font-weight: 650; }
QLabel#sub { color: #A5A5B4; font-size: 13px; }
QLabel#kicker { color: #AEAEBC; font-size: 11px; font-weight: 700; letter-spacing: 1.4px; }
QLabel#value { color: #FF6380; font-weight: 600; }
QLabel#chip { border-radius: 7px; background: #1D1D25; color: #D3D3DF; padding: 5px 9px; font-size: 12px; font-weight: 600; }
QLabel#version { border: 1px solid #303039; border-radius: 6px; padding: 2px 6px; color:#AEAEBC; font-size: 12px; }
QLabel#status { color: #FF6482; font-weight: 600; }
QLabel#key { border: 1px solid #3A3A45; border-bottom: 2px solid #454552; background: #23232B; border-radius: 6px; padding: 5px 10px; font-weight: 600; }
QFrame#rule { background: #272730; max-height: 1px; min-height: 1px; border: none; }
QPushButton, QComboBox { color: #F2F2F6; background: #202028; border: 1px solid #32323C; border-radius: 8px; padding: 8px 12px; font-weight: 550; min-height: 18px; }
QPushButton:hover, QComboBox:hover { background: #292933; border-color: #474752; }
QComboBox:focus, QPushButton:focus { border-color: #E84B69; }
QPushButton:pressed { background: #353541; }
QPushButton#primary { background: #E11D48; border: none; padding: 12px 20px; font-weight: 650; color: white; }
QPushButton#primary:hover { background: #F02B56; }
QPushButton#primary:pressed { background: #B7183B; }
QPushButton#primary:disabled { background: #3A222A; color: #8C7D82; }
QPushButton#quiet { background: transparent; color: #CBCBD6; border-color: transparent; }
QPushButton#quiet:hover { background: #282831; color: white; }
QPushButton#tab { background: transparent; color: #A5A5B6; border: none; border-radius: 0; border-bottom: 2px solid transparent; padding: 11px 10px; }
QPushButton#tab:hover { color: white; background: #17171D; }
QPushButton#tab:checked { border-bottom-color: #EF315A; color: white; }
QPushButton:disabled, QComboBox:disabled, QCheckBox:disabled, QPushButton#quiet:disabled { color: #757581; }
QComboBox::drop-down { border: none; width: 27px; }
QComboBox::down-arrow { image: url(ARROW_SVG); width: 14px; height: 14px; }
QComboBox QAbstractItemView, QMenu { background: #202028; color: #EEEEF4; border: 1px solid #363640; selection-background-color: #90304A; outline: none; padding: 5px; }
QMenu::item { padding: 7px 22px; }
QMenu::item:selected { background: #8A223B; }
QCheckBox { spacing: 8px; }
QCheckBox::indicator { width: 17px; height: 17px; border: 1px solid #51515E; background: #19191F; border-radius: 5px; }
QCheckBox::indicator:checked { background: #E11D48; border: 1px solid #EF4267; image: url(CHECK_SVG); }
QCheckBox::indicator:disabled { border-color: #30303B; background: #202029; }
QProgressBar { background: #282831; border: none; border-radius: 3px; max-height: 6px; }
QProgressBar::chunk { background: #EF315A; border-radius: 3px; }
QSlider::groove:horizontal { height: 5px; background: #343440; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #E11D48; border-radius: 2px; }
QSlider::handle:horizontal { width: 14px; margin: -5px 0; border-radius: 7px; background: #F4F4F8; }
QSlider:disabled { background: transparent; }
QScrollArea, QListWidget { border: none; background: transparent; outline: none; }
QScrollBar:vertical { width: 8px; background: transparent; margin: 2px 0; }
QScrollBar::handle:vertical { min-height: 32px; background: #3C3C47; border-radius: 4px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: none; }
QToolTip { border: 1px solid #34343D; color: white; background: #202028; padding: 5px; }
""".replace("CHECK_SVG", (ASSETS / "check.svg").as_posix()).replace(
    "ARROW_SVG", (ASSETS / "chevron.svg").as_posix()
)
