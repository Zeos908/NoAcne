"""Alerts: screen-edge glow, soft chime, notification, feedback card and the
optional competing-response prompt. Wording stays neutral and kind."""
from __future__ import annotations

from PySide6.QtCore import QEasingCurve, QRectF, Qt, QTimer, QUrl, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QGuiApplication, QLinearGradient, QPainter
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from .config import ASSETS_DIR, Settings

MESSAGES = {
    "picking": ("Hands check 👋", "Your hands found your face. Maybe give them something else to do?"),
    "nail_biting": ("Hands check 👋", "Fingers near your mouth. A fidget or a sip of water might help."),
    "hair": ("Hands check 👋", "Hands in your hair. Want to rest them for a moment?"),
    "face_touch": ("Face check 👋", "Hands near your face. Your skin says thanks for a break."),
}
ESCALATION = ("Still there? 🌿", "That's okay. Try a slow breath and set your hands down for a minute.")


def message_for(behavior: str, escalated: bool = False) -> tuple[str, str]:
    return ESCALATION if escalated else MESSAGES.get(behavior, MESSAGES["picking"])


class GlowOverlay(QWidget):
    """Frameless, translucent, click-through, always-on-top window that softly
    pulses color around the primary screen's edges."""

    def __init__(self):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
                         | Qt.WindowTransparentForInput | Qt.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.color = QColor("#7FB7FF")
        self.level = 0.0
        self.strength = 1.0
        self.anim = QVariantAnimation(self)
        self.anim.valueChanged.connect(self._on_value)
        self.anim.finished.connect(self.hide)

    def _on_value(self, v) -> None:
        self.level = float(v)
        self.update()

    def pulse(self, color: str, duration_ms: int = 2000, strength: float = 1.0, pulses: int = 2) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        self.setGeometry(screen.geometry())
        self.color = QColor(color)
        self.strength = strength
        self.anim.stop()
        self.anim.setDuration(duration_ms)
        self.anim.setStartValue(0.0)
        self.anim.setEndValue(0.0)
        for i in range(pulses):
            a = (2 * i + 1) / (2 * pulses)
            self.anim.setKeyValueAt(a, 1.0)
            if i < pulses - 1:
                self.anim.setKeyValueAt((2 * i + 2) / (2 * pulses), 0.35)
        self.anim.setEasingCurve(QEasingCurve.InOutSine)
        self.show()
        self.raise_()
        self.anim.start()

    def paintEvent(self, _):
        if self.level <= 0.001:
            return
        p = QPainter(self)
        w, h = self.width(), self.height()
        depth = int(min(w, h) * 0.07 * (0.8 + 0.4 * self.strength))
        alpha = int(170 * self.level * self.strength)
        c0 = QColor(self.color)
        c0.setAlpha(min(255, alpha))
        c1 = QColor(self.color)
        c1.setAlpha(0)
        for rect, start, end in (
            (QRectF(0, 0, w, depth), (0, 0), (0, depth)),
            (QRectF(0, h - depth, w, depth), (0, h), (0, h - depth)),
            (QRectF(0, 0, depth, h), (0, 0), (depth, 0)),
            (QRectF(w - depth, 0, depth, h), (w, 0), (w - depth, 0)),
        ):
            g = QLinearGradient(*start, *end)
            g.setColorAt(0, c0)
            g.setColorAt(1, c1)
            p.fillRect(rect, g)
        p.end()


class _FloatingCard(QWidget):
    """Base for small cards in the bottom-right corner that don't steal focus."""

    def __init__(self):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
                         | Qt.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        self.frame = QFrame()
        self.frame.setObjectName("floatCard")
        self.frame.setStyleSheet(
            "#floatCard { background: white; border: 1px solid #E5E7EB; border-radius: 12px; }"
            "QLabel { color: #1F2937; } QLabel#t { font-size: 12pt; font-weight: 600; }"
            "QLabel#b { color: #4B5563; }"
            "QPushButton { padding: 5px 12px; border-radius: 6px; border: 1px solid #D1D5DB; background: white; }"
            "QPushButton:hover { background: #E8F0FE; }"
            "QPushButton#primary { background: #5B8DEF; color: white; border: none; }")
        outer.addWidget(self.frame)
        self.body = QVBoxLayout(self.frame)
        self.body.setContentsMargins(16, 14, 16, 12)

    def place(self, offset: int = 0) -> None:
        self.adjustSize()
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        g = screen.availableGeometry()
        self.move(g.right() - self.width() - 16, g.bottom() - self.height() - 16 - offset)


class FeedbackCard(_FloatingCard):
    """Shows the nudge with 'False alarm' and 'Thanks' buttons; hides itself."""
    false_alarm = Signal()
    confirmed = Signal()

    def __init__(self):
        super().__init__()
        self.title = QLabel(objectName="t")
        self.text = QLabel(objectName="b")
        self.text.setWordWrap(True)
        self.text.setFixedWidth(300)
        row = QHBoxLayout()
        self.btn_false = QPushButton("False alarm")
        self.btn_false.setToolTip("That wasn't me picking. NoAcne will learn from this.")
        self.btn_ok = QPushButton("Thanks", objectName="primary")
        self.btn_ok.setToolTip("Yes, that was it.")
        row.addWidget(self.btn_false)
        row.addStretch()
        row.addWidget(self.btn_ok)
        self.body.addWidget(self.title)
        self.body.addWidget(self.text)
        self.body.addLayout(row)
        self.btn_false.clicked.connect(lambda: (self.false_alarm.emit(), self.hide()))
        self.btn_ok.clicked.connect(lambda: (self.confirmed.emit(), self.hide()))
        self.timer = QTimer(self, singleShot=True, timeout=self.hide)

    def show_message(self, title: str, text: str, timeout_ms: int = 12000) -> None:
        self.title.setText(title)
        self.text.setText(text)
        self.place()
        self.show()
        self.raise_()
        self.timer.start(timeout_ms)


class CompetingResponseCard(_FloatingCard):
    """Habit reversal's competing response: 60 s of something incompatible."""

    def __init__(self, seconds: int = 60):
        super().__init__()
        self.seconds = seconds
        self.left = seconds
        t = QLabel("Try this for a minute", objectName="t")
        b = QLabel("Clench your fists gently, or hold something (a pen, a stress ball, your mug) "
                   "until the timer ends.", objectName="b")
        b.setWordWrap(True)
        b.setFixedWidth(300)
        self.count = QLabel()
        self.count.setAlignment(Qt.AlignCenter)
        self.count.setStyleSheet("font-size: 26pt; font-weight: 600; color: #5B8DEF;")
        done = QPushButton("Done", objectName="primary")
        done.clicked.connect(self.hide)
        for w in (t, b, self.count, done):
            self.body.addWidget(w)
        self.timer = QTimer(self, interval=1000, timeout=self._tick)

    def start(self, offset: int = 0) -> None:
        self.left = self.seconds
        self._render()
        self.place(offset)
        self.show()
        self.timer.start()

    def _tick(self) -> None:
        self.left -= 1
        self._render()
        if self.left <= 0:
            self.timer.stop()
            self.count.setText("Nice 🌿")
            QTimer.singleShot(2500, self.hide)

    def _render(self) -> None:
        self.count.setText(f"{self.left}s")


class AlertManager:
    """Fires whichever alert styles the user chose."""

    def __init__(self, tray=None):
        self.tray = tray
        self.glow = GlowOverlay()
        self.card = FeedbackCard()
        self.competing = CompetingResponseCard()
        self.sound = None
        try:
            from PySide6.QtMultimedia import QSoundEffect
            self.sound = QSoundEffect()
            self.sound.setSource(QUrl.fromLocalFile(str(ASSETS_DIR / "chime.wav")))
        except Exception:  # QtMultimedia missing: sound just stays off
            self.sound = None

    def play_chime(self, volume: float) -> None:
        if self.sound is not None:
            self.sound.setVolume(max(0.0, min(1.0, volume)))
            self.sound.play()

    def fire(self, behavior: str, s: Settings, escalated: bool = False) -> None:
        title, text = message_for(behavior, escalated)
        if s.alert_glow:
            self.glow.pulse(s.glow_color, 3000 if escalated else 2000,
                            1.35 if escalated else 1.0, 3 if escalated else 2)
        if s.alert_sound:
            self.play_chime(min(1.0, s.sound_volume * (1.3 if escalated else 1.0)))
        if s.alert_notification and self.tray is not None:
            from PySide6.QtWidgets import QSystemTrayIcon
            self.tray.showMessage(title, text, QSystemTrayIcon.Information, 5000)
        if s.feedback_card:
            self.card.show_message(title, text)
        if s.alert_competing and not escalated:
            offset = self.card.height() + 8 if self.card.isVisible() else 0
            self.competing.start(offset)
