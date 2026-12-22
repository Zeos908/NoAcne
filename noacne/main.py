"""NoAcne tray app: `python -m noacne.main`."""
from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime

from PySide6.QtCore import QLockFile, QObject, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices
from PySide6.QtWidgets import QApplication, QMenu, QMessageBox, QSystemTrayIcon

from .alerts import AlertManager
from .config import (APP_NAME, BFRB_BEHAVIORS, TLC_URL, Settings, Tuning, config_dir,
                     data_dir)
from .ui_common import STATE_COLORS, apply_theme, make_icon

log = logging.getLogger("noacne")

STATE_TEXT = {"starting": "Starting…", "running": "Watching gently", "paused": "Paused",
              "off_hours": "Outside focus hours (camera off)", "no_camera": "Camera unavailable",
              "error": "Not running"}


class RetrainThread(QThread):
    done = Signal(object)  # meta dict or Exception

    def run(self) -> None:
        try:
            from .train import retrain_with_feedback
            self.done.emit(retrain_with_feedback())
        except Exception as e:  # pragma: no cover - background safety net
            log.exception("retrain failed")
            self.done.emit(e)


class NoAcneApp(QObject):
    def __init__(self, app: QApplication, tuning: Tuning | None = None):
        super().__init__()
        from .storage import Storage
        self.app = app
        self.t = tuning or Tuning()
        self.settings = Settings.load()
        self.storage = Storage()
        self.session_id: int | None = None
        self.last_alert = None  # detector.Episode of the latest alert
        self.worker = None
        self.windows: dict[str, object] = {}
        self.retrainer: RetrainThread | None = None
        self.state = "starting"
        self._warned_camera = False

        self.tray = QSystemTrayIcon(make_icon(STATE_COLORS["starting"]))
        self.tray.setToolTip(APP_NAME)
        self.alerts = AlertManager(self.tray)
        self.alerts.card.false_alarm.connect(lambda: self.false_alarm(from_card=True))
        self.alerts.card.confirmed.connect(self.confirmed)
        self._build_menu()
        self.tray.activated.connect(self._on_tray_activated)
        self.tray.show()

        self._decay_offsets()
        self.timer = QTimer(self, interval=30_000, timeout=self._tick)
        self.timer.start()

    # ------------------------------------------------------------------ menu
    def _build_menu(self) -> None:
        m = QMenu()
        self.status_action = QAction("Starting…")
        self.status_action.setEnabled(False)
        m.addAction(self.status_action)
        m.addSeparator()
        self.fa_action = m.addAction("That wasn't me picking (false alarm)")
        self.fa_action.triggered.connect(lambda: self.false_alarm(from_card=False))
        m.addSeparator()
        pause = m.addMenu("Pause")
        pause.addAction("15 minutes").triggered.connect(lambda: self.pause(15 * 60))
        pause.addAction("1 hour").triggered.connect(lambda: self.pause(3600))
        pause.addAction("Until tomorrow").triggered.connect(lambda: self.pause("tomorrow"))
        pause.addAction("Until I resume").triggered.connect(lambda: self.pause("forever"))
        self.resume_action = m.addAction("Resume")
        self.resume_action.triggered.connect(lambda: self.pause(None))
        m.addSeparator()
        m.addAction("Dashboard").triggered.connect(self.show_dashboard)
        m.addAction("Demo mode").triggered.connect(self.show_demo)
        m.addAction("Settings").triggered.connect(self.show_settings)
        dev = m.addMenu("More")
        dev.addAction("Demo without camera (synthetic replay)").triggered.connect(self.show_synthetic_demo)
        dev.addAction("Get support (TLC Foundation)").triggered.connect(
            lambda: QDesktopServices.openUrl(QUrl(TLC_URL)))
        m.addSeparator()
        m.addAction("Quit NoAcne").triggered.connect(self.quit)
        self.menu = m
        self.tray.setContextMenu(m)

    def _on_tray_activated(self, reason) -> None:
        if reason in (QSystemTrayIcon.Trigger, QSystemTrayIcon.DoubleClick):
            self.show_dashboard()

    # -------------------------------------------------------------- lifecycle
    def start(self) -> None:
        if not self.settings.onboarded:
            self.run_onboarding()
        else:
            self.ensure_worker()

    def ensure_worker(self):
        if self.worker is not None:
            return self.worker
        from .tracker import ModelsMissing, model_paths
        try:
            model_paths()
        except ModelsMissing as e:
            self._set_state("error", str(e))
            QMessageBox.warning(None, APP_NAME, str(e))
            return None
        from .camera import DetectionWorker
        self.worker = DetectionWorker(self.settings, self.t)
        self.worker.state_changed.connect(self._set_state)
        self.worker.detection_event.connect(self.on_event)
        self.worker.fps_measured.connect(self._on_fps)
        self.worker.start()
        return self.worker

    def quit(self) -> None:
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(5000)  # flushes the open episode through on_event
            self.app.processEvents()
        self._end_session()
        self.tray.hide()
        self.storage.close()
        self.app.quit()

    # ------------------------------------------------------------------ state
    def _set_state(self, state: str, detail: str = "") -> None:
        self.state = state
        if state == "running":
            if self.session_id is None:
                self.session_id = self.storage.start_session()
            self._warned_camera = False
        else:
            self._end_session()
        text = STATE_TEXT.get(state, state)
        if state == "paused" and self.worker is not None:
            until = self.worker.paused_until()
            if until != float("inf"):
                text += f" until {datetime.fromtimestamp(until):%H:%M}"
        self.status_action.setText(text)
        self.tray.setIcon(make_icon(STATE_COLORS.get(state, STATE_COLORS["paused"])))
        self.tray.setToolTip(f"{APP_NAME}: {text}")
        self.resume_action.setVisible(state == "paused")
        if state in ("no_camera", "error") and detail and not self._warned_camera:
            self._warned_camera = True
            self.tray.showMessage(APP_NAME, detail, QSystemTrayIcon.Warning, 15000)

    def _end_session(self) -> None:
        if self.session_id is not None:
            self.storage.end_session(self.session_id)
            self.session_id = None

    def _on_fps(self, fps: float) -> None:
        self.tray.setToolTip(f"{APP_NAME}: {STATE_TEXT.get(self.state, self.state)} ({fps:.0f} fps)")

    def pause(self, what) -> None:
        w = self.worker or self.ensure_worker()
        if w is None:
            return
        if what is None:
            w.resume()
        elif what == "tomorrow":
            w.pause_until_tomorrow()
        elif what == "forever":
            w.pause_for(None)
        else:
            w.pause_for(float(what))

    def _tick(self) -> None:
        self._decay_offsets()
        if self.state == "paused" and self.worker is not None:
            self._set_state("paused")  # refresh "until" text

    # ----------------------------------------------------------------- events
    def on_event(self, ev) -> None:
        from .platform_win import active_app_name
        ep = ev.episode
        if ev.kind in ("alert", "escalate"):
            if ep is not None and self.settings.log_active_app and not ep.active_app:
                ep.active_app = active_app_name()
            if ev.kind == "alert":
                self.last_alert = ep
            self.alerts.fire(ev.behavior, self.settings, escalated=ev.kind == "escalate")
            for w in self._open_views():
                w.on_event(ev)
        elif ev.kind == "episode_end" and ep is not None:
            if self.settings.log_active_app and not ep.active_app:
                ep.active_app = active_app_name()
            self.storage.save_episode(ep)
            dash = self.windows.get("dashboard")
            if dash is not None and dash.isVisible():
                dash.refresh()

    def _open_views(self):
        return [w for k, w in self.windows.items() if k in ("demo",) and w.isVisible()]

    # --------------------------------------------------------- personalization
    def false_alarm(self, from_card: bool) -> None:
        ep = self.last_alert
        if ep is None or ep.feedback == "false_alarm" or (time.time() - (ep.alert_ts or 0)) > 15 * 60:
            if not from_card:
                self.tray.showMessage(APP_NAME, "There's no recent alert to mark.",
                                      QSystemTrayIcon.Information, 4000)
            return
        ep.feedback = "false_alarm"
        if ep.db_id is not None:
            self.storage.set_feedback(ep.db_id, "false_alarm")
        if ep.alert_vector is not None:
            from .features import FEATURE_NAMES
            self.storage.add_feedback_sample(FEATURE_NAMES, ep.alert_vector, "benign")
        b = ep.alert_behavior or ep.behavior
        s = self.settings
        s.threshold_offsets[b] = round(min(s.threshold_offsets.get(b, 0.0) + self.t.false_alarm_step,
                                           self.t.threshold_max - s.thresholds.get(b, 0.7)), 3)
        s.last_false_alarm_ts = time.time()
        s.save()
        if self.worker is not None:
            self.worker.update_settings(s)
            self.worker.request_quiet()
        if not from_card:
            self.tray.showMessage(APP_NAME, "Thanks. NoAcne will be a little less jumpy about that.",
                                  QSystemTrayIcon.Information, 4000)
        self._maybe_retrain()

    def confirmed(self) -> None:
        ep = self.last_alert
        if ep is None or ep.feedback:
            return
        ep.feedback = "confirmed"
        if ep.db_id is not None:
            self.storage.set_feedback(ep.db_id, "confirmed")
        b = ep.alert_behavior or ep.behavior
        if ep.alert_vector is not None and b in BFRB_BEHAVIORS:
            from .features import FEATURE_NAMES
            self.storage.add_feedback_sample(FEATURE_NAMES, ep.alert_vector, b)
            self._maybe_retrain()

    def _maybe_retrain(self) -> None:
        n = self.storage.feedback_count()
        if n < self.t.retrain_min_samples or n % 5 != 0:
            return
        if self.retrainer is not None and self.retrainer.isRunning():
            return
        self.retrainer = RetrainThread()
        self.retrainer.done.connect(self._on_retrained)
        self.retrainer.start()

    def _on_retrained(self, result) -> None:
        if isinstance(result, Exception):
            return
        log.info("personal model retrained: %s", result)
        if self.worker is not None:
            self.worker.reload_scorer()

    def _decay_offsets(self) -> None:
        """Slowly undo false-alarm threshold bumps after a few quiet days."""
        s, now = self.settings, time.time()
        if not any(v > 0 for v in s.threshold_offsets.values()):
            s.last_offset_decay_ts = now
            return
        if now - s.last_false_alarm_ts < 3 * 86400:
            return
        last = max(s.last_offset_decay_ts, s.last_false_alarm_ts + 3 * 86400)
        days = (now - last) / 86400
        if days < 1:
            return
        dec = self.t.false_alarm_decay_per_day * int(days)
        s.threshold_offsets = {k: round(max(0.0, v - dec), 3) for k, v in s.threshold_offsets.items()}
        s.last_offset_decay_ts = now
        s.save()
        if self.worker is not None:
            self.worker.update_settings(s)

    # ---------------------------------------------------------------- windows
    def _show(self, key: str, factory):
        w = self.windows.get(key)
        if w is None or not w.isVisible():
            w = factory()
            self.windows[key] = w
        w.show()
        w.raise_()
        w.activateWindow()
        return w

    def show_dashboard(self) -> None:
        from .dashboard import Dashboard
        w = self._show("dashboard", lambda: Dashboard(self.settings, self.storage))
        w.settings = self.settings
        w.refresh()

    def show_demo(self) -> None:
        from .debug_view import LiveView
        worker = self.ensure_worker()
        if worker is None:
            return

        def make():
            v = LiveView(self.settings, self.t, demo=True)
            v.resize(1100, 580)
            worker.add_preview_client()
            worker.preview.connect(v.on_preview)
            v.set_scorer_name(worker.pipeline.scorer.name if worker.pipeline else "heuristic")
            v.set_status(STATE_TEXT.get(self.state, self.state) if self.state != "running" else "Starting camera…")

            def closed():
                worker.remove_preview_client()
                try:
                    worker.preview.disconnect(v.on_preview)
                except (RuntimeError, TypeError):
                    pass
            v.closed.connect(closed)
            return v
        self._show("demo", make)
        if self.state == "paused":
            worker.resume()

    def show_synthetic_demo(self) -> None:
        from .debug_view import LiveView, ReplayDriver
        from .synth import demo_sequence

        def make():
            v = LiveView(self.settings, self.t, demo=True)
            v.setWindowTitle("NoAcne - Demo (synthetic replay, no camera)")
            v.resize(1100, 580)
            v._driver = ReplayDriver(v, demo_sequence(), self.settings)
            v.closed.connect(v._driver.timer.stop)
            return v
        self._show("synthetic_demo", make)

    def _model_info(self) -> str:
        from .detector import load_scorer
        sc = load_scorer(self.settings.use_classifier)
        if sc.name == "heuristic":
            return "Detection: heuristic rules (no trained model found)."
        meta = getattr(sc, "meta", {}) or {}
        src = meta.get("source") or ("personalized" if meta.get("personal_samples") else "")
        return f"Detection: trained classifier ({src})." if src else "Detection: trained classifier."

    def show_settings(self) -> None:
        from .settings_ui import SettingsDialog
        dlg = self.windows.get("settings")
        if dlg is not None and dlg.isVisible():
            dlg.raise_()
            dlg.activateWindow()
            return
        dlg = SettingsDialog(self.settings, self._model_info())
        dlg.saved.connect(self.apply_settings)
        dlg.test_alert.connect(lambda s: self.alerts.fire("picking", s))
        dlg.pause_requested.connect(self.pause)
        dlg.delete_requested.connect(self.delete_all_data)
        dlg.reset_learning.connect(self._reset_learning)
        self.windows["settings"] = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def apply_settings(self, s: Settings) -> None:
        from .platform_win import IS_WINDOWS, set_start_with_windows
        if IS_WINDOWS and s.start_with_windows != self.settings.start_with_windows:
            if not set_start_with_windows(s.start_with_windows):
                QMessageBox.warning(None, APP_NAME, "Couldn't change the Windows startup setting.")
        s.threshold_offsets = dict(self.settings.threshold_offsets)  # keep learned offsets
        self.settings = s
        s.save()
        if self.worker is not None:
            self.worker.update_settings(s)
        dash = self.windows.get("dashboard")
        if dash is not None:
            dash.settings = s
            if dash.isVisible():
                dash.refresh()

    def _reset_learning(self) -> None:
        self.settings.threshold_offsets = {k: 0.0 for k in self.settings.threshold_offsets}
        self.settings.save()
        if self.worker is not None:
            self.worker.update_settings(self.settings)

    def delete_all_data(self) -> None:
        from .detector import personal_model_path
        self.storage.delete_all()
        personal_model_path().unlink(missing_ok=True)
        self.last_alert = None
        self._reset_learning()
        if self.worker is not None:
            self.worker.reload_scorer()
        dash = self.windows.get("dashboard")
        if dash is not None and dash.isVisible():
            dash.refresh()

    def run_onboarding(self) -> None:
        from .settings_ui import Onboarding
        wiz = Onboarding(self.settings, self.ensure_worker)
        wiz.test_alert.connect(lambda s: self.alerts.fire("picking", s))
        self.windows["onboarding"] = wiz

        def finished(result):
            s = wiz.result_settings()
            if not result:  # closed early: keep defaults but don't nag again next time
                s = self.settings
                s.onboarded = True
            self.apply_settings(s)
            self.ensure_worker()
            self.tray.showMessage(APP_NAME, "NoAcne is running in the tray. Right-click the hand "
                                  "icon any time.", QSystemTrayIcon.Information, 6000)
        wiz.finished.connect(finished)
        wiz.show()
        wiz.raise_()
        wiz.activateWindow()


def selftest() -> int:
    """Check a build without a camera: models load, tracking runs, the demo
    sequence alerts on picking and not on chin resting. Prints OK / FAIL."""
    import numpy as np

    from .detector import load_scorer
    from .replay import replay_frames
    from .synth import demo_sequence
    from .tracker import Tracker
    lines: list[str] = []

    def say(msg: str) -> None:  # also kept in a file: the windowed exe has no console
        print(msg)
        lines.append(msg)
    try:
        tr = Tracker()
        fr = tr.process(np.zeros((480, 640, 3), np.uint8), time.time(), 1)
        tr.close()
        say(f"tracker ok (face found on blank image: {fr.face is not None})")
        scorer = load_scorer(True)
        say(f"scorer: {scorer.name}")
        (_, rest), (_, pick) = demo_sequence()
        s = Settings(mode="bfrb")
        r1, r2 = replay_frames(rest, s, scorer), replay_frames(pick, s, scorer)
        ok = not r1.alerts and any(a.behavior == "picking" for a in r2.alerts)
        say(f"demo replay: chin rest alerts={[a.behavior for a in r1.alerts]}, "
              f"picking alerts={[a.behavior for a in r2.alerts]}")
        from .alerts import ASSETS_DIR
        ok = ok and (ASSETS_DIR / "chime.wav").exists()
        say("SELFTEST OK" if ok else "SELFTEST FAIL")
        return 0 if ok else 1
    except Exception as e:
        say(f"SELFTEST FAIL: {e!r}")
        return 1
    finally:
        try:
            (data_dir() / "selftest.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        except OSError:
            pass


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="NoAcne: gentle face-touch and skin-picking awareness")
    ap.add_argument("--onboarding", action="store_true", help="show the first-run wizard again")
    ap.add_argument("--selftest", action="store_true", help="check models and detection, then exit")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        sys.exit(selftest())
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.FileHandler(data_dir() / "noacne.log", encoding="utf-8")]
                        + ([logging.StreamHandler()] if sys.stderr else []))  # none under pythonw
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setQuitOnLastWindowClosed(False)
    apply_theme(app)
    app.setWindowIcon(make_icon())

    lock = QLockFile(str(config_dir() / "noacne.lock"))
    lock.setStaleLockTime(0)
    if not lock.tryLock(100):
        QMessageBox.information(None, APP_NAME, "NoAcne is already running. Look for the hand icon in "
                                "the system tray (it may be under the ^ arrow).")
        return
    if not QSystemTrayIcon.isSystemTrayAvailable():
        QMessageBox.warning(None, APP_NAME, "No system tray found. NoAcne needs one to run in the background.")
        return

    noacne = NoAcneApp(app)
    if a.onboarding:
        noacne.settings.onboarded = False
    noacne.start()
    app.aboutToQuit.connect(lambda: noacne.worker and (noacne.worker.stop(), noacne.worker.wait(3000)))
    code = app.exec()
    lock.unlock()
    sys.exit(code)


if __name__ == "__main__":
    main()
