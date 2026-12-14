"""Shared look and feel: colors, stylesheet, the tray icon."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

ACCENT = "#5B8DEF"
ACCENT_SOFT = "#E8F0FE"
TEXT = "#1F2937"
MUTED = "#6B7280"
BG = "#FAFAFB"
CARD = "#FFFFFF"
OK = "#3BA776"
WARM = "#F2A65A"

STATE_COLORS = {"running": ACCENT, "paused": "#9CA3AF", "off_hours": "#9CA3AF",
                "no_camera": WARM, "error": WARM, "starting": "#9CA3AF"}

STYLESHEET = f"""
QWidget {{ font-size: 10pt; color: {TEXT}; }}
QDialog, QMainWindow, QWizard {{ background: {BG}; }}
QLabel#title {{ font-size: 16pt; font-weight: 600; }}
QLabel#subtitle {{ color: {MUTED}; }}
QLabel#bigNumber {{ font-size: 22pt; font-weight: 600; color: {ACCENT}; }}
QLabel#banner {{ background: #FFF4E5; color: #8A4B08; padding: 6px 10px; border-radius: 6px; }}
QFrame#card {{ background: {CARD}; border: 1px solid #E5E7EB; border-radius: 10px; }}
QPushButton {{ padding: 6px 14px; border-radius: 6px; border: 1px solid #D1D5DB; background: white; }}
QPushButton:hover {{ background: {ACCENT_SOFT}; }}
QPushButton:checked {{ background: {ACCENT_SOFT}; border: 1px solid {ACCENT}; color: {ACCENT}; }}
QPushButton#primary {{ background: {ACCENT}; color: white; border: none; }}
QPushButton#primary:hover {{ background: #4A7BDC; }}
QTabWidget::pane {{ border: 1px solid #E5E7EB; border-radius: 8px; background: white; }}
QTabBar::tab {{ padding: 6px 14px; }}
QGroupBox {{ font-weight: 600; border: 1px solid #E5E7EB; border-radius: 8px; margin-top: 12px; padding: 10px; background: white; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; }}
"""


def make_icon(color: str = ACCENT, size: int = 64, dot: str | None = None) -> QIcon:
    """A soft circle with a simple open-hand glyph. `dot` adds a status dot."""
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    s = size / 64.0
    p.setBrush(QBrush(QColor(color)))
    p.setPen(Qt.NoPen)
    p.drawEllipse(QRectF(2 * s, 2 * s, 60 * s, 60 * s))
    # palm
    p.setBrush(QBrush(QColor("white")))
    path = QPainterPath()
    path.addRoundedRect(QRectF(20 * s, 30 * s, 24 * s, 20 * s), 9 * s, 9 * s)
    p.drawPath(path)
    pen = QPen(QColor("white"), 5.2 * s, Qt.SolidLine, Qt.RoundCap)
    p.setPen(pen)
    for x, top in ((24, 17), (30, 13), (36, 14), (42, 19)):
        p.drawLine(QPointF(x * s, 34 * s), QPointF(x * s, top * s))
    p.drawLine(QPointF(21 * s, 40 * s), QPointF(14 * s, 31 * s))  # thumb
    if dot:
        p.setPen(QPen(QColor("white"), 2 * s))
        p.setBrush(QBrush(QColor(dot)))
        p.drawEllipse(QRectF(42 * s, 42 * s, 20 * s, 20 * s))
    p.end()
    return QIcon(pm)
