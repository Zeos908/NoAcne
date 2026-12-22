"""Settings window and the first-launch onboarding wizard."""
from __future__ import annotations

import copy
import sys

from PySide6.QtCore import QTime, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QColorDialog, QComboBox, QDialog,
                               QDialogButtonBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                               QMessageBox, QProgressBar, QPushButton, QRadioButton, QSlider,
                               QTabWidget, QTimeEdit, QVBoxLayout, QWidget, QWizard, QWizardPage)

from .config import (APP_VERSION, BEHAVIOR_LABELS, BFRB_BEHAVIORS, TLC_URL, Settings,
                     data_dir, sensitivity_to_threshold, threshold_to_sensitivity)
from .platform_win import IS_WINDOWS
from .ui_common import STYLESHEET, apply_theme, heading_html, make_icon

PRIVACY_TEXT = (
    "<b>Your camera never leaves your computer.</b><br>"
    "NoAcne looks at the webcam image only to find the positions of your hands and face, "
    "right here on this device. No video or photos are saved or uploaded. NoAcne stores only "
    "small notes about each moment it noticed: when, which kind, which part of the face, "
    "and your feedback. You can delete all of it at any time.")
MEDICAL_TEXT = (
    "NoAcne is not a medical device and does not diagnose or treat anything. It supports "
    "awareness, the first step of habit reversal training. For real support with skin picking, "
    f"nail biting or hair pulling, visit the TLC Foundation for BFRBs at "
    f"<a href='{TLC_URL}'>{TLC_URL}</a>.")
GOALS = [("bfrb", "Picking / biting / pulling habits"),
         ("skin", "Touching my face less (skin care)"),
         ("both", "Both")]
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _wrap(text: str, rich: bool = False) -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(True)
    if rich:
        lab.setTextFormat(Qt.RichText)
        lab.setOpenExternalLinks(True)
    return lab


class GoalPicker(QWidget):
    """'What do you want help with?' + which BFRB behaviors to watch."""

    def __init__(self, s: Settings):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.group = QButtonGroup(self)
        for key, label in GOALS:
            rb = QRadioButton(label)
            rb.setProperty("key", key)
            rb.setChecked(s.mode == key)
            self.group.addButton(rb)
            lay.addWidget(rb)
        self.box = QGroupBox("Habits to watch for")
        bl = QVBoxLayout(self.box)
        self.checks = {}
        for b in BFRB_BEHAVIORS:
            cb = QCheckBox(BEHAVIOR_LABELS[b])
            cb.setChecked(bool(s.behaviors.get(b, True)))
            self.checks[b] = cb
            bl.addWidget(cb)
        lay.addWidget(self.box)
        self.group.buttonToggled.connect(lambda *_: self._sync())
        self._sync()

    def mode(self) -> str:
        b = self.group.checkedButton()
        return b.property("key") if b else "both"

    def _sync(self) -> None:
        self.box.setEnabled(self.mode() != "skin")

    def apply(self, s: Settings) -> None:
        s.mode = self.mode()
        for b, cb in self.checks.items():
            s.behaviors[b] = cb.isChecked()


class AlertChoices(QWidget):
    test_requested = Signal()

    def __init__(self, s: Settings):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.glow = QCheckBox("Soft glow around the screen edges")
        self.sound = QCheckBox("Gentle chime")
        self.notify = QCheckBox("System notification")
        self.card = QCheckBox("Small card with a \"False alarm\" button (helps NoAcne learn)")
        self.competing = QCheckBox("Suggest a 60-second competing response (from habit reversal training)")
        for cb, val in ((self.glow, s.alert_glow), (self.sound, s.alert_sound),
                        (self.notify, s.alert_notification), (self.card, s.feedback_card),
                        (self.competing, s.alert_competing)):
            cb.setChecked(val)
            lay.addWidget(cb)
        row = QHBoxLayout()
        row.addWidget(QLabel("Volume"))
        self.volume = QSlider(Qt.Horizontal)
        self.volume.setRange(0, 100)
        self.volume.setValue(int(s.sound_volume * 100))
        row.addWidget(self.volume)
        self.color_btn = QPushButton("Glow color…")
        self.color = s.glow_color
        self.color_btn.clicked.connect(self._pick_color)
        row.addWidget(self.color_btn)
        lay.addLayout(row)
        test = QPushButton("Try an alert")
        test.clicked.connect(self.test_requested.emit)
        lay.addWidget(test, 0, Qt.AlignLeft)

    def _pick_color(self) -> None:
        c = QColorDialog.getColor(QColor(self.color), self, "Glow color")
        if c.isValid():
            self.color = c.name()

    def apply(self, s: Settings) -> None:
        s.alert_glow = self.glow.isChecked()
        s.alert_sound = self.sound.isChecked()
        s.alert_notification = self.notify.isChecked()
        s.feedback_card = self.card.isChecked()
        s.alert_competing = self.competing.isChecked()
        s.sound_volume = self.volume.value() / 100
        s.glow_color = self.color


class SettingsDialog(QDialog):
    saved = Signal(object)  # Settings
    test_alert = Signal(object)  # Settings (unsaved preview)
    pause_requested = Signal(object)  # seconds | "tomorrow" | None (resume)
    delete_requested = Signal()
    reset_learning = Signal()

    def __init__(self, settings: Settings, model_info: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle("NoAcne - Settings")
        self.setWindowIcon(make_icon())
        self.setStyleSheet(STYLESHEET)
        self.resize(560, 600)
        self.s = copy.deepcopy(settings)
        tabs = QTabWidget()
        tabs.addTab(self._general(), "Detection")
        tabs.addTab(self._alerts(), "Alerts")
        tabs.addTab(self._schedule(), "Schedule")
        tabs.addTab(self._privacy(), "Privacy")
        tabs.addTab(self._about(model_info), "About")
        bb = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        bb.accepted.connect(self._save)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(tabs)
        lay.addWidget(bb)

    # ----------------------------------------------------------------- tabs
    def _general(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        cam = QGroupBox("Camera")
        cl = QHBoxLayout(cam)
        self.camera = QComboBox()
        fill_camera_combo(self.camera, self.s.camera_index)
        detect = QPushButton("Find cameras")
        detect.clicked.connect(self._detect_cameras)
        cl.addWidget(self.camera, 1)
        cl.addWidget(detect)
        lay.addWidget(cam)

        goal = QGroupBox("What do you want help with?")
        gl = QVBoxLayout(goal)
        self.goal = GoalPicker(self.s)
        gl.addWidget(self.goal)
        lay.addWidget(goal)

        sens = QGroupBox("Sensitivity")
        fl = QFormLayout(sens)
        fl.addRow(_wrap("Lower sensitivity means fewer alerts. NoAcne also gets a little less "
                        "sensitive each time you mark a false alarm."))
        self.sliders = {}
        for b in (*BFRB_BEHAVIORS, "face_touch"):
            sl = QSlider(Qt.Horizontal)
            sl.setRange(0, 100)
            sl.setValue(threshold_to_sensitivity(self.s.thresholds.get(b, 0.7)))
            self.sliders[b] = sl
            fl.addRow(BEHAVIOR_LABELS[b], sl)
        row = QHBoxLayout()
        self.use_clf = QCheckBox("Use the trained classifier when available")
        self.use_clf.setChecked(self.s.use_classifier)
        reset = QPushButton("Reset learning")
        reset.setToolTip("Forget the sensitivity changes made by your false-alarm feedback.")
        reset.clicked.connect(self._reset_learning)
        row.addWidget(self.use_clf, 1)
        row.addWidget(reset)
        fl.addRow(row)
        self.pose = QCheckBox("Also look for hands on top of my head (uses a little more CPU)")
        self.pose.setToolTip("Uses a body-pose model to notice hands in your hair that the hand "
                             "tracker can't see, like both hands on top of your head.")
        self.pose.setChecked(self.s.pose_fallback)
        fl.addRow(self.pose)
        lay.addWidget(sens)
        lay.addStretch()
        return w

    def _alerts(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        box = QGroupBox("When NoAcne notices something")
        bl = QVBoxLayout(box)
        self.alerts = AlertChoices(self.s)
        self.alerts.test_requested.connect(self._test)
        bl.addWidget(self.alerts)
        lay.addWidget(box)
        lay.addWidget(_wrap("Alerts are always gentle and private. After one, NoAcne stays quiet for "
                            "a while (30 s, or 10 s for face touching)."))
        lay.addStretch()
        return w

    def _schedule(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        box = QGroupBox("Focus hours")
        bl = QVBoxLayout(box)
        self.focus = QCheckBox("Only watch during these hours (camera is off otherwise)")
        self.focus.setChecked(self.s.focus_enabled)
        bl.addWidget(self.focus)
        days = QHBoxLayout()
        self.day_checks = []
        for i, d in enumerate(DAYS):
            cb = QCheckBox(d)
            cb.setChecked(i in self.s.focus_days)
            self.day_checks.append(cb)
            days.addWidget(cb)
        bl.addLayout(days)
        times = QHBoxLayout()
        self.t_start = QTimeEdit(QTime.fromString(self.s.focus_start, "HH:mm"))
        self.t_end = QTimeEdit(QTime.fromString(self.s.focus_end, "HH:mm"))
        for te in (self.t_start, self.t_end):
            te.setDisplayFormat("HH:mm")
        times.addWidget(QLabel("From"))
        times.addWidget(self.t_start)
        times.addWidget(QLabel("to"))
        times.addWidget(self.t_end)
        times.addStretch()
        bl.addLayout(times)
        lay.addWidget(box)

        pbox = QGroupBox("Take a break")
        pl = QHBoxLayout(pbox)
        for label, val in (("15 min", 15 * 60), ("1 hour", 3600), ("Until tomorrow", "tomorrow"),
                           ("Resume", None)):
            b = QPushButton(label)
            b.clicked.connect(lambda _=False, v=val: self.pause_requested.emit(v))
            pl.addWidget(b)
        lay.addWidget(pbox)

        self.autostart = QCheckBox("Start NoAcne when I sign in to Windows")
        self.autostart.setChecked(self.s.start_with_windows)
        self.autostart.setVisible(IS_WINDOWS)
        lay.addWidget(self.autostart)
        lay.addStretch()
        return w

    def _privacy(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addWidget(_wrap(PRIVACY_TEXT, rich=True))
        self.active_app = QCheckBox("Also note which app was in front (only its name, like "
                                    "chrome.exe; never window titles)")
        self.active_app.setChecked(self.s.log_active_app)
        self.active_app.setEnabled(IS_WINDOWS)
        lay.addWidget(self.active_app)
        self.sample = QCheckBox("Show sample data in the dashboard (for demos)")
        self.sample.setChecked(self.s.show_sample_data)
        lay.addWidget(self.sample)
        row = QHBoxLayout()
        open_btn = QPushButton("Open data folder")
        open_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(data_dir()))))
        delete = QPushButton("Delete all my data…", objectName="danger")
        delete.clicked.connect(self._delete)
        row.addWidget(open_btn)
        row.addStretch()
        row.addWidget(delete)
        lay.addLayout(row)
        lay.addStretch()
        return w

    def _about(self, model_info: str) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        t = QLabel("NoAcne", objectName="title")
        lay.addWidget(t)
        lay.addWidget(QLabel(f"Version {APP_VERSION}", objectName="subtitle"))
        lay.addWidget(_wrap(MEDICAL_TEXT, rich=True))
        if model_info:
            lay.addWidget(_wrap(model_info))
        lay.addStretch()
        return w

    # -------------------------------------------------------------- actions
    def _detect_cameras(self) -> None:
        # Windows: refresh the list of camera names (picks up newly plugged-in ones).
        names = fill_camera_combo(self.camera, int(self.camera.currentData()))
        if names:
            QMessageBox.information(self, "Cameras", "Cameras on this PC:\n\n" + "\n".join(
                f"• {n}" for n in names) + "\n\nPick one from the list, then press Save.")
            return
        # No names available: test which camera numbers actually open.
        from .camera import list_cameras
        self.setCursor(Qt.WaitCursor)
        try:
            found = list_cameras()
        finally:
            self.unsetCursor()
        if not found:
            from .camera import camera_help
            QMessageBox.information(self, "No cameras found", camera_help())
            return
        QMessageBox.information(self, "Cameras", "Working cameras: " + ", ".join(f"Camera {i}" for i in found)
                                + "\n\n(The camera NoAcne is using right now may not show up here.)")

    def _collect(self) -> Settings:
        s = copy.deepcopy(self.s)
        s.camera_index = int(self.camera.currentData())
        self.goal.apply(s)
        for b, sl in self.sliders.items():
            s.thresholds[b] = sensitivity_to_threshold(sl.value())
        s.use_classifier = self.use_clf.isChecked()
        s.pose_fallback = self.pose.isChecked()
        self.alerts.apply(s)
        s.focus_enabled = self.focus.isChecked()
        s.focus_days = [i for i, cb in enumerate(self.day_checks) if cb.isChecked()]
        s.focus_start = self.t_start.time().toString("HH:mm")
        s.focus_end = self.t_end.time().toString("HH:mm")
        s.start_with_windows = self.autostart.isChecked()
        s.log_active_app = self.active_app.isChecked()
        s.show_sample_data = self.sample.isChecked()
        return s

    def _test(self) -> None:
        self.test_alert.emit(self._collect())

    def _reset_learning(self) -> None:
        self.s.threshold_offsets = {k: 0.0 for k in self.s.threshold_offsets}
        self.reset_learning.emit()
        QMessageBox.information(self, "Reset", "Sensitivity learning has been reset.")

    def _delete(self) -> None:
        r = QMessageBox.question(
            self, "Delete all data?",
            "This permanently deletes every logged moment, your feedback, and what NoAcne "
            "learned from it. Settings are kept. This can't be undone.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if r == QMessageBox.Yes:
            self.delete_requested.emit()
            QMessageBox.information(self, "Deleted", "All your data has been deleted.")

    def _save(self) -> None:
        self.saved.emit(self._collect())
        self.accept()


# ------------------------------------------------------------------ onboarding

class _Page(QWizardPage):
    def __init__(self, title: str, text: str = "", rich: bool = False):
        super().__init__()
        self.setTitle(heading_html(title))
        self.lay = QVBoxLayout(self)
        if text:
            self.lay.addWidget(_wrap(text, rich))


def fill_camera_combo(combo: QComboBox, selected: int) -> list[str]:
    """Fill a camera dropdown with camera names (Windows), or "Camera 0..4"
    when names aren't available. Item data is the camera index. Returns the
    names shown ([] when falling back to numbers)."""
    from .platform_win import camera_labels, camera_names
    names = camera_labels(camera_names())
    combo.blockSignals(True)
    combo.clear()
    if names:
        for i, label in enumerate(names):
            combo.addItem(label, i)
    else:
        for i in range(5):
            combo.addItem(f"Camera {i}" + (" (default)" if i == 0 else ""), i)
    idx = combo.findData(selected)
    if idx < 0:  # the saved camera is unplugged right now: keep it selectable
        combo.addItem(f"Camera {selected} (not connected)", selected)
        idx = combo.count() - 1
    combo.setCurrentIndex(idx)
    combo.blockSignals(False)
    return names


class CameraCheckPage(_Page):
    """10-second check that the camera can see the face and hands."""
    DURATION = 10.0

    def __init__(self, worker_getter, settings: Settings | None = None):
        super().__init__("Let's check the camera",
                         "Sit as you normally would, then raise a hand near your face for a few "
                         "seconds. This takes about 10 seconds.<br><br>"
                         + ("If the camera doesn't start, open Windows Settings &gt; Privacy &amp; security "
                            "&gt; Camera and turn on <b>Let desktop apps access your camera</b>."
                            if IS_WINDOWS else ""), rich=True)
        self.worker_getter = worker_getter
        self.s = settings
        # Camera picker, shown only when the PC has more than one camera.
        self.camera = QComboBox()
        names = fill_camera_combo(self.camera, settings.camera_index if settings else 0)
        self.camera.currentIndexChanged.connect(self._camera_changed)
        cam_row = QWidget()
        rl = QHBoxLayout(cam_row)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(QLabel("Camera:"))
        rl.addWidget(self.camera, 1)
        self.lay.addWidget(cam_row)
        cam_row.setVisible(settings is not None and len(names) > 1)
        self.video = QLabel("Camera preview")
        self.video.setAlignment(Qt.AlignCenter)
        self.video.setFixedSize(400, 300)
        self.video.setStyleSheet("background: #1c261b; color: #c9cdbd; border-radius: 8px;")
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.result = QLabel("")
        self.result.setWordWrap(True)
        self.start_btn = QPushButton("Start check", objectName="primary")
        self.start_btn.clicked.connect(self.start)
        self.lay.addWidget(self.video, 0, Qt.AlignCenter)
        self.lay.addWidget(self.progress)
        self.lay.addWidget(self.result)
        self.lay.addWidget(self.start_btn, 0, Qt.AlignLeft)
        self.timer = QTimer(self, interval=200, timeout=self._tick)
        self.n = self.face = self.hand = 0
        self.t = 0.0
        self.worker = None

    def start(self) -> None:
        self.worker = self.worker_getter()
        if self.worker is None:
            self.result.setText("Camera tracking isn't available (model files missing?). You can "
                                "finish setup and fix this later.")
            return
        self.n = self.face = self.hand = 0
        self.t = 0.0
        self._use_camera(self.worker)
        self.worker.add_preview_client()
        self.worker.preview.connect(self._on_preview)
        self.worker.state_changed.connect(self._on_state)
        self.start_btn.setEnabled(False)
        self.result.setText("Watching…")
        self.timer.start()

    def _use_camera(self, worker) -> None:
        """Point the running worker at the camera chosen on this page."""
        if self.s is None or worker is None or worker.settings.camera_index == self.s.camera_index:
            return
        ws = copy.deepcopy(worker.settings)
        ws.camera_index = self.s.camera_index
        worker.update_settings(ws)

    def _camera_changed(self) -> None:
        if self.s is None or self.camera.currentData() is None:
            return
        self.s.camera_index = int(self.camera.currentData())
        if self.worker is not None:  # check running: switch now and start counting again
            self._use_camera(self.worker)
            self.n = self.face = self.hand = 0
            self.t = 0.0
            self.result.setText("Switching camera…")

    def _on_state(self, state, detail) -> None:
        if state in ("no_camera", "error"):
            self.result.setText(detail)

    def _on_preview(self, img, scores, st) -> None:
        from PySide6.QtGui import QPixmap
        self.video.setPixmap(QPixmap.fromImage(img).scaled(self.video.size(), Qt.KeepAspectRatio))
        self.n += 1
        self.face += bool(st.valid and not st.face_stale)
        self.hand += bool(st.tip_uv is not None)

    def _tick(self) -> None:
        self.t += 0.2
        self.progress.setValue(int(min(1.0, self.t / self.DURATION) * 100))
        if self.t >= self.DURATION:
            self.stop()
            face_ok = self.n > 0 and self.face / self.n > 0.6
            if self.n == 0:
                self.result.setText("No camera frames arrived. Check the camera permission above, "
                                    "then try again. You can also continue and fix it later.")
            elif face_ok and self.hand:
                self.result.setText("✅ Looks great: NoAcne can see your face and hands.")
            elif face_ok:
                self.result.setText("Your face is clear, but no hand showed up. Make sure your hands "
                                    "are in view when they come up to your face.")
            else:
                self.result.setText("NoAcne had trouble seeing your face. Try more light in front of you, "
                                    "or move the camera so your whole face is in view.")
            self.start_btn.setText("Check again")
            self.start_btn.setEnabled(True)

    def stop(self) -> None:
        self.timer.stop()
        if self.worker is not None:
            try:
                self.worker.preview.disconnect(self._on_preview)
                self.worker.state_changed.disconnect(self._on_state)
            except (RuntimeError, TypeError):
                pass
            self.worker.remove_preview_client()
            self.worker = None

    def cleanupPage(self) -> None:
        self.stop()


class Onboarding(QWizard):
    test_alert = Signal(object)

    def __init__(self, settings: Settings, worker_getter):
        super().__init__()
        self.setWindowTitle("Welcome to NoAcne")
        self.setWindowIcon(make_icon())
        self.setStyleSheet(STYLESHEET)
        self.setWizardStyle(QWizard.ModernStyle)
        self.setTitleFormat(Qt.RichText)
        self.resize(640, 620)
        self.s = copy.deepcopy(settings)
        self.addPage(_Page(
            "Welcome to NoAcne 👋",
            "Picking, nail biting and hair pulling often happen on autopilot. NoAcne uses your "
            "webcam to notice when your hands go to your face, and sends a gentle, private nudge "
            "so you can choose what to do next.<br><br>"
            "That's <i>awareness training</i>, the first step of habit reversal training. NoAcne "
            "also shows your patterns over time, like when and where it happens most.<br><br>"
            + MEDICAL_TEXT, rich=True))
        self.addPage(_Page("Your privacy", PRIVACY_TEXT, rich=True))
        goal = _Page("What do you want help with?")
        self.goal = GoalPicker(self.s)
        goal.lay.addWidget(self.goal)
        goal.lay.addStretch()
        self.addPage(goal)
        self.cam = CameraCheckPage(worker_getter, self.s)
        self.addPage(self.cam)
        alerts = _Page("How should NoAcne nudge you?")
        self.alerts = AlertChoices(self.s)
        self.alerts.test_requested.connect(lambda: self.test_alert.emit(self._collect()))
        alerts.lay.addWidget(self.alerts)
        alerts.lay.addStretch()
        self.addPage(alerts)
        self.addPage(_Page(
            "You're all set 🌿",
            "NoAcne now runs quietly in the system tray (bottom-right of the taskbar; it may be "
            "under the ^ arrow). Right-click the hand icon to pause, see your dashboard, mark a "
            "false alarm or change settings.<br><br>If an alert was wrong, tap <b>False alarm</b>. "
            "NoAcne learns from it.", rich=True))

    def _collect(self) -> Settings:
        s = copy.deepcopy(self.s)
        self.goal.apply(s)
        self.alerts.apply(s)
        s.onboarded = True
        return s

    def result_settings(self) -> Settings:
        return self._collect()

    def done(self, r) -> None:
        self.cam.stop()
        super().done(r)


if __name__ == "__main__":  # manual preview
    from PySide6.QtWidgets import QApplication
    app = QApplication(sys.argv)
    apply_theme(app)
    d = SettingsDialog(Settings.load())
    d.show()
    sys.exit(app.exec())
