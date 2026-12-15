"""Shared look and feel: the Forest Canopy theme (colors, fonts, stylesheet)
and the tray icon.

Forest Canopy palette: Forest Green #2d4a2b, Sage #7d8471, Olive #a4ac86,
Ivory #faf9f6. Headers use FreeSerif Bold, body text FreeSans (GNU FreeFont,
bundled in assets/fonts so the app looks the same on every PC).

Readability adjustments (WCAG contrast on Ivory): Sage is 3.7:1, below the
4.5:1 needed for small text, so muted text uses a deeper sage (5.3:1). Olive
(2.3:1) is used only for fills, never for text.
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (QBrush, QColor, QFont, QFontDatabase, QIcon, QPainter, QPainterPath,
                           QPen, QPixmap)

from .config import ASSETS_DIR

# --- Forest Canopy palette
FOREST = "#2d4a2b"  # primary dark green: buttons, headings, key data
SAGE = "#7d8471"  # muted green accent: secondary bars, borders
OLIVE = "#a4ac86"  # light accent: fills, glow, benign bar
IVORY = "#faf9f6"  # backgrounds

# --- derived tokens
TEXT = "#1f2b1d"  # body text (14:1 on Ivory)
HEADING = FOREST
MUTED = "#646b5a"  # deeper sage for small secondary text (5.3:1)
ACCENT = FOREST
ACCENT_HOVER = "#3b5f38"
ACCENT_SOFT = "#eceee3"  # olive tint for hover/checked/banners
BORDER = "#dcdfd0"
BG = IVORY
CARD = "#ffffff"
OK = FOREST
WARM = "#9a5b3c"  # earthy clay for "needs attention" (camera missing, recording)
DANGER = "#8f3b2b"  # destructive actions (delete data)
TRACK = "#eef0e8"  # empty part of progress bars
ICON_GREEN = "#4a7046"  # lighter forest so the tray icon shows on dark taskbars

# White tick drawn on checked checkboxes (Qt paths in stylesheets use "/").
CHECK_IMG = (ASSETS_DIR / "check.png").as_posix()
DOT_IMG = (ASSETS_DIR / "radio_dot.png").as_posix()

HEADER_FONT = "FreeSerif"
BODY_FONT = "FreeSans"

STATE_COLORS = {"running": ICON_GREEN, "paused": OLIVE, "off_hours": OLIVE,
                "no_camera": WARM, "error": WARM, "starting": OLIVE}

STYLESHEET = f"""
QWidget {{ font-family: "{BODY_FONT}"; font-size: 10.5pt; color: {TEXT}; }}
QDialog, QMainWindow, QWizard, QScrollArea, QScrollArea > QWidget > QWidget {{ background: {BG}; }}
QLabel#title {{ font-family: "{HEADER_FONT}"; font-size: 18pt; font-weight: 700; color: {HEADING}; }}
QLabel#cardTitle {{ font-family: "{HEADER_FONT}"; font-size: 13pt; font-weight: 700; color: {HEADING}; }}
QLabel#subtitle {{ color: {MUTED}; }}
QLabel#bigNumber {{ font-family: "{HEADER_FONT}"; font-size: 24pt; font-weight: 700; color: {FOREST}; }}
QLabel#encourage {{ color: {FOREST}; font-size: 11.5pt; }}
QLabel#banner {{ background: {ACCENT_SOFT}; color: {FOREST}; border: 1px solid {OLIVE};
                padding: 6px 10px; border-radius: 6px; }}
QFrame#card {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px; }}
QPushButton {{ padding: 6px 14px; border-radius: 6px; border: 1px solid {SAGE}; background: {CARD};
              color: {FOREST}; }}
QPushButton:hover {{ background: {ACCENT_SOFT}; }}
QPushButton:checked {{ background: {ACCENT_SOFT}; border: 1px solid {FOREST}; font-weight: 700; }}
QPushButton#primary {{ background: {FOREST}; color: {IVORY}; border: none; }}
QPushButton#primary:hover {{ background: {ACCENT_HOVER}; }}
QPushButton#danger {{ color: {DANGER}; border: 1px solid {DANGER}; }}
QTabWidget::pane {{ border: 1px solid {BORDER}; border-radius: 8px; background: {CARD}; }}
QTabBar::tab {{ padding: 7px 16px; color: {MUTED}; background: transparent; border: none; }}
QTabBar::tab:selected {{ color: {FOREST}; font-weight: 700; border-bottom: 2px solid {FOREST}; }}
QGroupBox {{ border: 1px solid {BORDER}; border-radius: 8px; margin-top: 16px; padding: 12px 10px 10px 10px;
            background: {CARD}; font-family: "{HEADER_FONT}"; font-size: 11.5pt; font-weight: 700; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {HEADING}; }}
QSlider::groove:horizontal {{ height: 6px; background: {TRACK}; border-radius: 3px; }}
QSlider::sub-page:horizontal {{ background: {SAGE}; border-radius: 3px; }}
QSlider::handle:horizontal {{ background: {FOREST}; width: 16px; height: 16px; margin: -6px 0; border-radius: 8px; }}
QProgressBar {{ border: 1px solid {BORDER}; border-radius: 6px; background: {TRACK}; text-align: center; height: 18px; }}
QProgressBar::chunk {{ background: {SAGE}; border-radius: 5px; }}
QCheckBox::indicator:checked {{ background: {FOREST}; border: 1px solid {FOREST}; image: url("{CHECK_IMG}"); }}
QRadioButton::indicator:checked {{ background: {FOREST}; border: 1px solid {FOREST}; image: url("{DOT_IMG}"); }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 14px; height: 14px; border: 1px solid {SAGE}; background: {CARD}; }}
QRadioButton::indicator {{ border-radius: 7px; }}
QCheckBox::indicator {{ border-radius: 3px; }}
QListWidget {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 8px; }}
QListWidget::item:selected {{ background: {ACCENT_SOFT}; color: {FOREST}; }}
QComboBox, QTimeEdit {{ padding: 4px 8px; border: 1px solid {SAGE}; border-radius: 6px; background: {CARD}; }}
QComboBox QAbstractItemView {{ background: {CARD}; border: 1px solid {BORDER}; outline: none;
                              selection-background-color: {ACCENT_SOFT}; selection-color: {FOREST}; }}
QMenu {{ background: {CARD}; border: 1px solid {BORDER}; }}
QMenu::item {{ padding: 6px 22px; }}
QMenu::item:selected {{ background: {ACCENT_SOFT}; color: {FOREST}; }}
QMenu::item:disabled {{ color: {MUTED}; }}
"""

# Floating alert cards are separate top-level windows; they get the same look.
CARD_STYLESHEET = f"""
#floatCard {{ background: {IVORY}; border: 1px solid {OLIVE}; border-radius: 12px; }}
QLabel {{ color: {TEXT}; font-family: "{BODY_FONT}"; font-size: 10.5pt; }}
QLabel#t {{ font-family: "{HEADER_FONT}"; font-size: 14pt; font-weight: 700; color: {FOREST}; }}
QLabel#b {{ color: {MUTED}; }}
QLabel#count {{ font-family: "{HEADER_FONT}"; font-size: 28pt; font-weight: 700; color: {FOREST}; }}
QPushButton {{ padding: 5px 12px; border-radius: 6px; border: 1px solid {SAGE}; background: {CARD};
              color: {FOREST}; font-family: "{BODY_FONT}"; }}
QPushButton:hover {{ background: {ACCENT_SOFT}; }}
QPushButton#primary {{ background: {FOREST}; color: {IVORY}; border: none; }}
QPushButton#primary:hover {{ background: {ACCENT_HOVER}; }}
"""

_fonts_loaded = False


def load_fonts() -> None:
    """Register the bundled GNU FreeFont files once per process."""
    global _fonts_loaded
    if _fonts_loaded:
        return
    for f in sorted((ASSETS_DIR / "fonts").glob("*.ttf")):
        QFontDatabase.addApplicationFont(str(f))
    _fonts_loaded = True


def apply_theme(app) -> None:
    """Fonts + stylesheet for a QApplication. Call right after creating it."""
    load_fonts()
    app.setFont(QFont(BODY_FONT, 10))
    app.setStyleSheet(STYLESHEET)


def heading_html(text: str, size_pt: int = 16) -> str:
    """Rich-text heading for places a stylesheet can't reach (wizard titles)."""
    return (f'<span style="font-family:\'{HEADER_FONT}\'; font-size:{size_pt}pt; '
            f'font-weight:700; color:{HEADING};">{text}</span>')


def make_icon(color: str = ICON_GREEN, size: int = 64, dot: str | None = None) -> QIcon:
    """A soft circle with an ivory ring (visible on dark and light taskbars)
    and a simple open-hand glyph. `dot` adds a status dot."""
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    s = size / 64.0
    p.setBrush(QBrush(QColor(color)))
    p.setPen(QPen(QColor(IVORY), 2.5 * s))
    p.drawEllipse(QRectF(2.5 * s, 2.5 * s, 59 * s, 59 * s))
    # palm
    p.setPen(Qt.NoPen)
    p.setBrush(QBrush(QColor(IVORY)))
    path = QPainterPath()
    path.addRoundedRect(QRectF(20 * s, 30 * s, 24 * s, 20 * s), 9 * s, 9 * s)
    p.drawPath(path)
    pen = QPen(QColor(IVORY), 5.2 * s, Qt.SolidLine, Qt.RoundCap)
    p.setPen(pen)
    for x, top in ((24, 17), (30, 13), (36, 14), (42, 19)):
        p.drawLine(QPointF(x * s, 34 * s), QPointF(x * s, top * s))
    p.drawLine(QPointF(21 * s, 40 * s), QPointF(14 * s, 31 * s))  # thumb
    if dot:
        p.setPen(QPen(QColor(IVORY), 2 * s))
        p.setBrush(QBrush(QColor(dot)))
        p.drawEllipse(QRectF(42 * s, 42 * s, 20 * s, 20 * s))
    p.end()
    return QIcon(pm)
