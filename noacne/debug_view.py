"""Live camera view with landmarks, face regions and the detector's scores.

    python -m noacne.debug_view              # live webcam (dev view)
    python -m noacne.debug_view --camera 1
    python -m noacne.debug_view --replay data/p01/picking/clip.npz
    python -m noacne.debug_view --synthetic-demo   # no camera needed

The same widget is the tray's "Demo mode": judges can watch the classifier
decide "resting" vs "picking" in real time.
"""
from __future__ import annotations

import argparse
import sys
import time

from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPixmap
from PySide6.QtWidgets import (QApplication, QFrame, QHBoxLayout, QLabel, QSizePolicy,
                               QVBoxLayout, QWidget)

from .config import BEHAVIOR_LABELS, Settings, Tuning
from .ui_common import (FOREST, IVORY, MUTED, OLIVE, SAGE, STYLESHEET, TEXT, TRACK, apply_theme,
                        make_icon)

VIDEO_BG = "background: #1c261b; color: #c9cdbd; border-radius: 10px;"

BAR_ORDER = [("benign", "Benign / resting"), ("picking", BEHAVIOR_LABELS["picking"]),
             ("nail_biting", BEHAVIOR_LABELS["nail_biting"]), ("hair", BEHAVIOR_LABELS["hair"]),
             ("face_touch", BEHAVIOR_LABELS["face_touch"] + " (skin care)")]


class ScoreBars(QWidget):
    def __init__(self, settings: Settings, tuning: Tuning):
        super().__init__()
        self.settings, self.t = settings, tuning
        self.scores: dict[str, float] = {}
        self.setMinimumSize(300, 46 * len(BAR_ORDER))

    def set_scores(self, scores: dict[str, float]) -> None:
        self.scores = scores
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w = self.width()
        row = 46
        f = QFont(self.font())
        for i, (key, label) in enumerate(BAR_ORDER):
            y = i * row
            v = float(self.scores.get(key, 0.0))
            thr = None if key == "benign" else self.settings.threshold(key, self.t)
            hot = thr is not None and v >= thr
            f.setBold(hot)
            p.setFont(f)
            p.setPen(QColor(TEXT))
            p.drawText(QRectF(0, y, w - 50, 20), Qt.AlignLeft | Qt.AlignVCenter, label)
            p.setPen(QColor(MUTED))
            p.drawText(QRectF(w - 50, y, 50, 20), Qt.AlignRight | Qt.AlignVCenter, f"{v:.2f}")
            track = QRectF(0, y + 22, w, 14)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(TRACK))
            p.drawRoundedRect(track, 7, 7)
            color = QColor(OLIVE) if key == "benign" else QColor(FOREST if hot else SAGE)
            p.setBrush(color)
            p.drawRoundedRect(QRectF(0, y + 22, max(0.0, min(1.0, v)) * w, 14), 7, 7)
            if thr is not None:
                x = thr * w
                p.setPen(QColor(TEXT))
                p.drawLine(int(x), int(y + 19), int(x), int(y + 39))
        p.end()


class LiveView(QWidget):
    closed = Signal()

    def __init__(self, settings: Settings, tuning: Tuning | None = None, demo: bool = False):
        super().__init__()
        self.setWindowTitle("NoAcne - Demo mode" if demo else "NoAcne - Debug view")
        self.setWindowIcon(make_icon())
        self.setStyleSheet(STYLESHEET)
        self.t = tuning or Tuning()
        self.video = QLabel("Starting camera…")
        self.video.setAlignment(Qt.AlignCenter)
        self.video.setMinimumSize(640, 480)
        self.video.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.video.setStyleSheet(VIDEO_BG)

        side = QFrame(objectName="card")
        side.setFixedWidth(340)
        sl = QVBoxLayout(side)
        title = QLabel("What the AI sees", objectName="title")
        self.scorer_label = QLabel("", objectName="subtitle")
        self.region = QLabel("Region: -")
        self.region.setStyleSheet("font-size: 12pt;")
        self.dist = QLabel("", objectName="subtitle")
        self.bars = ScoreBars(settings, self.t)
        self.alert = QLabel("")
        self.alert.setAlignment(Qt.AlignCenter)
        self.alert.setMinimumHeight(44)
        self.alert.setStyleSheet("font-size: 14pt; font-weight: 600; border-radius: 8px;")
        self.contact = QLabel("", objectName="subtitle")
        hint = QLabel("Skin picking: the classifier's confidence over the last 2 seconds. "
                      "Nail biting (fingertip on the lips or knuckle at the upper lip) and hair "
                      "pulling (any part of the hand in the hair) are contact timers: they cross "
                      "the black tick after about 1 s and 2 s of contact. An alert needs ~1 s "
                      "above the tick.", objectName="subtitle")
        hint.setWordWrap(True)
        for wd in (title, self.scorer_label, self.region, self.dist, self.contact, self.bars, self.alert, hint):
            sl.addWidget(wd)
        sl.addStretch()
        lay = QHBoxLayout(self)
        lay.addWidget(self.video, 1)
        lay.addWidget(side)
        self._alert_clear = QTimer(self, singleShot=True, timeout=lambda: self._show_alert(None))

    def set_scorer_name(self, name: str) -> None:
        self.scorer_label.setText(f"Scoring: {'trained classifier' if name == 'classifier' else 'heuristic rules'}")

    def set_status(self, text: str) -> None:
        self.video.setText(text)

    def on_preview(self, qimage, scores, stats) -> None:
        pm = QPixmap.fromImage(qimage).scaled(self.video.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.video.setPixmap(pm)
        if scores:
            self.bars.set_scores(scores)
        if stats is not None:
            if not stats.valid:
                self.region.setText("Region: no face found")
            else:
                r = (stats.region or "-").replace("_", " ") if stats.tip_uv else "-"
                self.region.setText(f"Region: {r}{'  (touching)' if stats.near else ''}")
                self.dist.setText(f"Nearest fingertip: {stats.min_dist:.2f} face widths"
                                  if stats.tip_uv else "No hands near the face")
            hair = "hair (body pose)" if stats.pose_hair else "hair"
            touching = [name for name, on in (("lips", stats.lip_contact), (hair, stats.hair_contact)) if on]
            self.contact.setText("Contact: " + (" + ".join(touching) if touching else "-"))

    def on_event(self, ev) -> None:
        if ev.kind in ("alert", "escalate"):
            self._show_alert(ev.behavior, ev.kind == "escalate")

    def _show_alert(self, behavior, escalated=False) -> None:
        if behavior is None:
            self.alert.setText("")
            self.alert.setStyleSheet("font-size: 14pt; font-weight: 600; border-radius: 8px;")
            return
        label = BEHAVIOR_LABELS.get(behavior, behavior)
        self.alert.setText(f"{'Nudge' if escalated else 'Alert'}: {label}")
        self.alert.setStyleSheet("font-size: 14pt; font-weight: 700; border-radius: 8px;"
                                 f"background: {FOREST}; color: {IVORY};")
        self._alert_clear.start(4000)

    def closeEvent(self, e):
        self.closed.emit()
        super().closeEvent(e)


class ReplayDriver:
    """Feeds landmark clips (recorded or synthetic) through the pipeline at
    real speed and draws them, so the view works without a camera."""

    def __init__(self, view: LiveView, clips, settings: Settings, loop: bool = True):
        import numpy as np

        from .detector import load_scorer
        from .pipeline import Pipeline
        self.np = np
        self.view, self.clips, self.loop = view, clips, loop
        self.pipe = Pipeline(settings, view.t, load_scorer(settings.use_classifier))
        view.set_scorer_name(self.pipe.scorer.name)
        self.ci, self.fi = 0, 0
        self.offset = 0.0
        self.t0 = time.monotonic()
        self.timer = QTimer(interval=15, timeout=self.tick)
        self.timer.start()

    def tick(self) -> None:
        from .camera import to_qimage
        from .draw import _text, draw_frame, draw_status
        label, frames = self.clips[self.ci]
        now = time.monotonic() - self.t0
        out = None
        while self.fi < len(frames) and frames[self.fi].ts - frames[0].ts <= now:
            fr = frames[self.fi]
            # shift timestamps so consecutive clips form one continuous stream
            fr2 = type(fr)(fr.ts - frames[0].ts + self.offset, fr.width, fr.height,
                           fr.face, fr.face_stale, fr.hands)
            out = self.pipe.process(fr2)
            for ev in out.events:
                self.view.on_event(ev)
            self.fi += 1
        if out is not None:
            img = self.np.full((out.frame.height, out.frame.width, 3), 28, self.np.uint8)
            draw_frame(img, out.frame, out.stats, self.view.t.near_thr)
            draw_status(img, out.stats)
            _text(img, f"replay: {label}", (10, out.frame.height - 36), 0.6, (120, 255, 120))  # above "face held"
            self.view.on_preview(to_qimage(img), dict(self.pipe.last_scores), out.stats)
        if self.fi >= len(frames):
            self.offset += frames[-1].ts - frames[0].ts + 0.1
            self.ci, self.fi, self.t0 = self.ci + 1, 0, time.monotonic()
            if self.ci >= len(self.clips):
                if not self.loop:
                    self.timer.stop()
                    return
                self.ci = 0


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=None)
    ap.add_argument("--replay", nargs="+", default=None, help="landmark clip(s) (.npz) to play")
    ap.add_argument("--synthetic-demo", action="store_true", help="play the synthetic demo sequence")
    ap.add_argument("--heuristic", action="store_true", help="ignore the trained classifier")
    ap.add_argument("--demo", action="store_true", help="demo-mode window title")
    a = ap.parse_args(argv)

    app = QApplication.instance() or QApplication(sys.argv)
    apply_theme(app)
    settings = Settings.load()
    if a.camera is not None:
        settings.camera_index = a.camera
    if a.heuristic:
        settings.use_classifier = False
    view = LiveView(settings, demo=a.demo)
    view.resize(1080, 560)
    view.show()

    if a.replay or a.synthetic_demo:
        if a.replay:
            from pathlib import Path

            from .frames import frames_from_npz
            clips = [(Path(p).parent.name, frames_from_npz(p)[0]) for p in a.replay]
        else:
            from .synth import demo_sequence
            clips = demo_sequence()
        view._driver = ReplayDriver(view, clips, settings)  # keep a reference
    else:
        from .camera import DetectionWorker
        worker = DetectionWorker(settings)
        worker.add_preview_client()
        worker.preview.connect(view.on_preview)
        worker.detection_event.connect(view.on_event)
        worker.state_changed.connect(lambda st, d: view.set_status(d or st))
        worker.start()
        QTimer.singleShot(1500, lambda: view.set_scorer_name(
            worker.pipeline.scorer.name if worker.pipeline else "heuristic"))
        app.aboutToQuit.connect(lambda: (worker.stop(), worker.wait(3000)))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
