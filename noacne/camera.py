"""Capture + inference worker thread with adaptive frame rate.

The worker owns the camera, the MediaPipe tracker and the detection pipeline.
It talks to the UI only through Qt signals, so the UI thread never blocks.
"""
from __future__ import annotations

import logging
import sys
import threading
import time
from datetime import datetime, timedelta

import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from .config import Settings, Tuning

log = logging.getLogger(__name__)

CAMERA_HELP_WINDOWS = (
    "NoAcne couldn't open your camera.\n\n"
    "On Windows, check Settings > Privacy & security > Camera, and make sure both "
    "\"Camera access\" and \"Let desktop apps access your camera\" are on. "
    "Also close other apps that might be using the camera (Teams, Zoom, the Camera app), "
    "or pick a different camera in NoAcne's settings.")
CAMERA_HELP_OTHER = (
    "NoAcne couldn't open your camera. Check that no other app is using it, that this app "
    "has camera permission, or pick a different camera in NoAcne's settings.")


def camera_help() -> str:
    return CAMERA_HELP_WINDOWS if sys.platform == "win32" else CAMERA_HELP_OTHER


def open_camera(index: int):
    """Open a camera at 640x480. On Windows try DirectShow first (MSMF can be
    slow to open), then the default backend."""
    import cv2
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
    for be in backends:
        cap = cv2.VideoCapture(index, be)
        if cap is not None and cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # always read a fresh frame
            for _ in range(10):  # some webcams return a few empty frames while warming up
                ok, frame = cap.read()
                if ok and frame is not None:
                    return cap
                time.sleep(0.1)
        if cap is not None:
            cap.release()
    return None


def list_cameras(max_index: int = 5) -> list[int]:
    """Indices of cameras that open. Slow-ish; call from settings only."""
    found = []
    for i in range(max_index):
        cap = open_camera(i)
        if cap is not None:
            found.append(i)
            cap.release()
    return found


def in_focus_hours(s: Settings, now: datetime | None = None) -> bool:
    if not s.focus_enabled:
        return True
    now = now or datetime.now()

    def mins(hhmm: str) -> int:
        h, m = (int(x) for x in hhmm.split(":"))
        return h * 60 + m

    start, end, cur = mins(s.focus_start), mins(s.focus_end), now.hour * 60 + now.minute
    if start <= end:
        return now.weekday() in s.focus_days and start <= cur < end
    # Overnight window (e.g. 21:00-02:00): after midnight belongs to the previous day.
    if cur >= start:
        return now.weekday() in s.focus_days
    yesterday = (now - timedelta(days=1)).weekday()
    return cur < end and yesterday in s.focus_days


def to_qimage(bgr: np.ndarray) -> QImage:
    import cv2
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


class DetectionWorker(QThread):
    state_changed = Signal(str, str)  # state, detail: running|paused|off_hours|no_camera|error
    detection_event = Signal(object)  # detector.Event
    preview = Signal(object, object, object)  # QImage, scores dict, FrameStats
    fps_measured = Signal(float)
    raw_frame = Signal(object, object)  # FrameData (before occlusion fallback), BGR image or None

    def __init__(self, settings: Settings, tuning: Tuning | None = None, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.t = tuning or Tuning()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._paused_until = 0.0
        self._preview_clients = 0
        self._raw_clients = 0  # collect.py: >0 emit raw FrameData, 2 = also images
        self._reload_scorer = False
        self._camera_changed = False
        self._pending_false_alarm: float | None = None
        self.state = "starting"
        self.pipeline = None
        self.cpu_note = ""

    # ------------------------------------------------------------ control API
    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def pause_for(self, seconds: float | None) -> None:
        """None = until resumed."""
        with self._lock:
            self._paused_until = float("inf") if seconds is None else time.time() + seconds
        self._wake.set()

    def pause_until_tomorrow(self) -> None:
        tomorrow = (datetime.now() + timedelta(days=1)).replace(hour=0, minute=0, second=0)
        with self._lock:
            self._paused_until = tomorrow.timestamp()
        self._wake.set()

    def resume(self) -> None:
        with self._lock:
            self._paused_until = 0.0
        self._wake.set()

    def paused_until(self) -> float:
        with self._lock:
            return self._paused_until

    def update_settings(self, settings: Settings) -> None:
        with self._lock:
            if settings.camera_index != self.settings.camera_index:
                self._camera_changed = True
            if settings.use_classifier != self.settings.use_classifier:
                self._reload_scorer = True
            self.settings = settings
        self._wake.set()

    def reload_scorer(self) -> None:
        with self._lock:
            self._reload_scorer = True

    def add_preview_client(self) -> None:
        with self._lock:
            self._preview_clients += 1

    def set_raw_output(self, mode: int) -> None:
        """0 off, 1 landmarks only, 2 landmarks + images (dev --save-video only)."""
        with self._lock:
            self._raw_clients = mode

    def remove_preview_client(self) -> None:
        with self._lock:
            self._preview_clients = max(0, self._preview_clients - 1)

    def request_quiet(self) -> None:
        """After a false alarm: clear streaks and hold a full cooldown. The
        worker applies it between frames (the engine lives on its thread)."""
        with self._lock:
            self._pending_false_alarm = time.time()
        self._wake.set()

    # ------------------------------------------------------------------ loop
    def _set_state(self, state: str, detail: str = "") -> None:
        if state != self.state:
            self.state = state
            self.state_changed.emit(state, detail)

    def _handle_requests(self) -> None:
        with self._lock:
            fa, self._pending_false_alarm = self._pending_false_alarm, None
        if fa is not None and self.pipeline is not None:
            self.pipeline.engine.false_alarm(fa)

    def _flush(self) -> None:
        if self.pipeline is not None:
            for ev in self.pipeline.reset():
                self.detection_event.emit(ev)

    def run(self) -> None:  # noqa: C901 - one readable loop
        from .detector import load_scorer
        from .draw import draw_frame, draw_status
        from .pipeline import Pipeline
        from .tracker import ModelsMissing, Tracker

        try:
            tracker = Tracker()
        except ModelsMissing as e:
            self._set_state("error", str(e))
            return
        except Exception as e:  # pragma: no cover - platform specific
            log.exception("tracker init failed")
            self._set_state("error", f"Couldn't start hand/face tracking: {e}")
            return

        self.pipeline = Pipeline(self.settings, self.t, load_scorer(self.settings.use_classifier))
        cap = None
        t_mono0 = time.monotonic()
        fps_frames, fps_t0 = 0, time.monotonic()
        next_retry = 0.0
        try:
            while not self._stop.is_set():
                self._handle_requests()
                with self._lock:
                    settings = self.settings
                    paused = time.time() < self._paused_until
                    preview = self._preview_clients > 0
                    raw = self._raw_clients
                    reload_scorer, self._reload_scorer = self._reload_scorer, False
                    cam_changed, self._camera_changed = self._camera_changed, False
                if reload_scorer:
                    self.pipeline.scorer = load_scorer(settings.use_classifier)
                self.pipeline.reconfigure(settings)
                tracker.pose_enabled = settings.pose_fallback

                off_hours = not in_focus_hours(settings)
                if paused or off_hours or cam_changed:
                    if cap is not None:
                        cap.release()  # camera light goes off
                        cap = None
                        self._flush()
                    if paused or off_hours:
                        self._set_state("paused" if paused else "off_hours")
                        self._wake.wait(1.0)
                        self._wake.clear()
                        continue

                if cap is None:
                    if time.monotonic() < next_retry:
                        self._wake.wait(0.5)
                        self._wake.clear()
                        continue
                    cap = open_camera(settings.camera_index)
                    if cap is None:
                        self._set_state("no_camera", camera_help())
                        next_retry = time.monotonic() + 5.0
                        continue
                    self._set_state("running")

                t_start = time.monotonic()
                ok, frame = cap.read()
                if not ok or frame is None:
                    cap.release()
                    cap = None
                    self._flush()
                    self._set_state("no_camera", camera_help())
                    next_retry = time.monotonic() + 2.0
                    continue

                fr = tracker.process(frame, time.time(), int((time.monotonic() - t_mono0) * 1000))
                if raw:
                    self.raw_frame.emit(fr, frame.copy() if raw == 2 else None)
                out = self.pipeline.process(fr)
                for ev in out.events:
                    self.detection_event.emit(ev)
                if preview:
                    img = draw_frame(frame.copy(), out.frame, out.stats, self.t.near_thr)
                    draw_status(img, out.stats)
                    self.preview.emit(to_qimage(img), dict(self.pipeline.last_scores), out.stats)

                fps_frames += 1
                if time.monotonic() - fps_t0 >= 5.0:
                    self.fps_measured.emit(fps_frames / (time.monotonic() - fps_t0))
                    fps_frames, fps_t0 = 0, time.monotonic()

                fps = self.t.active_fps if (self.pipeline.is_active(out.stats) or preview) else self.t.idle_fps
                delay = 1.0 / fps - (time.monotonic() - t_start)
                if delay > 0:
                    self._wake.wait(delay)
                    self._wake.clear()
        finally:
            if cap is not None:
                cap.release()
            self._flush()
            tracker.close()
