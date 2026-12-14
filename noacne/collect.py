"""Labeled data collection: record landmark clips (never video) for training.

    python -m noacne.collect --participant p01
    python -m noacne.collect --participant p01 --seconds 10 --camera 1

Pick a label, press Record (or Space), act out the behavior, and the clip
stops by itself after --seconds (or press Stop). Clips are saved as
data/<participant>/<label>/<clip_id>.npz with per-frame face and hand
landmarks and timestamps only.

--save-video (dev only, off by default) ALSO writes an .mp4 next to each clip.
Don't use it with other people's data unless they agreed to it.
"""
from __future__ import annotations

import argparse
import sys
import time
import uuid
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (QApplication, QFrame, QHBoxLayout, QLabel, QListWidget,
                               QListWidgetItem, QPushButton, QVBoxLayout, QWidget)

from .config import Settings, project_root
from .frames import frames_to_npz
from .ui_common import OK, STYLESHEET, WARM, apply_theme, make_icon

LABELS = ["picking", "nail_biting", "hair", "resting_chin", "scratch", "glasses",
          "drinking", "eating", "other_near_face", "none"]
HINTS = {
    "picking": "Pinch or scrape at one spot on your face (cheek, chin, forehead, jaw…).",
    "nail_biting": "Bring fingertips or nails to your mouth and nibble.",
    "hair": "Twirl or tug a strand of hair, at the top or side of your head.",
    "resting_chin": "Rest your chin or cheek on your hand, relaxed and still.",
    "scratch": "A quick scratch on your face, then hands back down.",
    "glasses": "Push up or adjust your glasses (or pretend to), then hands down.",
    "drinking": "Take a sip from a mug or bottle, maybe twice.",
    "eating": "Eat a snack, bringing food to your mouth a few times.",
    "other_near_face": "Phone at your ear, hand on forehead, rubbing eyes, talking with your hands…",
    "none": "Type, use the mouse, or just sit. Hands away from your face.",
}
TARGET_PER_LABEL = 15


class Collector(QWidget):
    def __init__(self, out_dir: Path, participant: str, seconds: float, camera: int, save_video: bool):
        super().__init__()
        from .camera import DetectionWorker
        self.out_dir, self.pid, self.seconds, self.save_video = out_dir, participant, seconds, save_video
        self.setWindowTitle(f"NoAcne - Data collection ({participant})")
        self.setWindowIcon(make_icon())
        self.setStyleSheet(STYLESHEET)
        self.resize(1150, 620)
        settings = Settings.load()
        settings.camera_index = camera
        settings.focus_enabled = False
        self.worker = DetectionWorker(settings)
        self.worker.add_preview_client()
        self.worker.set_raw_output(2 if save_video else 1)
        self.worker.preview.connect(self.on_preview)
        self.worker.raw_frame.connect(self.on_raw)
        self.worker.state_changed.connect(lambda st, d: self.video.setText(d or st))

        self.video = QLabel("Starting camera…")
        self.video.setAlignment(Qt.AlignCenter)
        self.video.setMinimumSize(640, 480)
        self.video.setStyleSheet("background:#1c261b;color:#c9cdbd;border-radius:10px;")
        side = QFrame(objectName="card")
        side.setFixedWidth(380)
        sl = QVBoxLayout(side)
        sl.addWidget(QLabel(f"Participant: <b>{participant}</b>"))
        self.labels = QListWidget()
        for lab in LABELS:
            self.labels.addItem(QListWidgetItem(lab))
        self.labels.setCurrentRow(0)
        self.labels.currentRowChanged.connect(lambda *_: self._refresh())
        sl.addWidget(self.labels, 1)
        self.hint = QLabel(objectName="subtitle")
        self.hint.setWordWrap(True)
        sl.addWidget(self.hint)
        self.status = QLabel("")
        self.status.setStyleSheet("font-size: 13pt; font-weight: 600;")
        sl.addWidget(self.status)
        row = QHBoxLayout()
        self.rec = QPushButton("Record (Space)", objectName="primary")
        self.stop_btn = QPushButton("Stop")
        self.undo = QPushButton("Delete last clip")
        row.addWidget(self.rec)
        row.addWidget(self.stop_btn)
        sl.addLayout(row)
        sl.addWidget(self.undo)
        note = QLabel("Only landmark positions are saved, never video." if not save_video else
                      "⚠ --save-video is ON: video files are being saved too.")
        note.setWordWrap(True)
        note.setStyleSheet(f"color:{OK};" if not save_video else f"color:{WARM};font-weight:600;")
        sl.addWidget(note)
        lay = QHBoxLayout(self)
        lay.addWidget(self.video, 1)
        lay.addWidget(side)

        self.rec.clicked.connect(self.start_countdown)
        self.stop_btn.clicked.connect(self.stop_recording)
        self.undo.clicked.connect(self.delete_last)
        QShortcut(QKeySequence(Qt.Key_Space), self, activated=self.toggle)
        self.recording = False
        self.countdown = 0
        self.frames, self.images = [], []
        self.t0 = 0.0
        self.last_saved: list[Path] = []
        self.timer = QTimer(self, interval=100, timeout=self._tick)
        self.timer.start()
        self._refresh()
        self.worker.start()

    # ------------------------------------------------------------------ state
    def label(self) -> str:
        return LABELS[max(0, self.labels.currentRow())]

    def count(self, label: str) -> int:
        d = self.out_dir / self.pid / label
        return len(list(d.glob("*.npz"))) if d.exists() else 0

    def _refresh(self) -> None:
        for i, lab in enumerate(LABELS):
            n = self.count(lab)
            mark = "✓" if n >= TARGET_PER_LABEL else " "
            self.labels.item(i).setText(f"{mark} {lab:16s}  {n}/{TARGET_PER_LABEL} clips")
        self.hint.setText(HINTS[self.label()])
        if not self.recording and not self.countdown:
            self.status.setText("Ready")

    def toggle(self) -> None:
        if self.recording:
            self.stop_recording()
        elif not self.countdown:
            self.start_countdown()

    def start_countdown(self) -> None:
        self.countdown = 30  # 3 s in ticks
        self.labels.setEnabled(False)

    def _tick(self) -> None:
        if self.countdown:
            self.countdown -= 1
            self.status.setText(f"Get ready… {self.countdown // 10 + 1}")
            if self.countdown == 0:
                self.frames, self.images = [], []
                self.t0 = time.time()
                self.recording = True
        elif self.recording:
            left = self.seconds - (time.time() - self.t0)
            self.status.setText(f"● Recording {self.label()}  {max(0, left):.1f}s")
            self.status.setStyleSheet(f"font-size: 13pt; font-weight: 600; color: {WARM};")
            if left <= 0:
                self.stop_recording()

    def on_raw(self, fr, img) -> None:
        if self.recording:
            self.frames.append(fr)
            if img is not None:
                self.images.append(img)

    def on_preview(self, qimg, scores, st) -> None:
        self.video.setPixmap(QPixmap.fromImage(qimg).scaled(self.video.size(), Qt.KeepAspectRatio,
                                                            Qt.SmoothTransformation))

    def stop_recording(self) -> None:
        if not self.recording:
            self.countdown = 0
            self.labels.setEnabled(True)
            return
        self.recording = False
        self.labels.setEnabled(True)
        self.status.setStyleSheet("font-size: 13pt; font-weight: 600;")
        frames = self.frames
        if len(frames) < 10:
            self.status.setText("Too short, not saved")
            return
        t0 = frames[0].ts
        for f in frames:
            f.ts -= t0  # clip-relative time
        clip_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        path = self.out_dir / self.pid / self.label() / f"{clip_id}.npz"
        face_frac = sum(f.face is not None for f in frames) / len(frames)
        frames_to_npz(frames, path, {"participant": self.pid, "label": self.label(),
                                     "fps": len(frames) / max(1e-6, frames[-1].ts)})
        self.last_saved = [path]
        if self.save_video and self.images:
            import cv2
            vp = path.with_suffix(".mp4")
            h, w = self.images[0].shape[:2]
            vw = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"mp4v"), len(frames) / max(1e-6, frames[-1].ts), (w, h))
            for im in self.images:
                vw.write(im)
            vw.release()
            self.last_saved.append(vp)
        self.images = []
        warn = "  (face often not found: check lighting)" if face_frac < 0.6 else ""
        self._refresh()
        self.status.setText(f"Saved {len(frames)} frames{warn}")

    def delete_last(self) -> None:
        for p in self.last_saved:
            p.unlink(missing_ok=True)
        self._refresh()
        if self.last_saved:
            self.status.setText("Deleted last clip")
        self.last_saved = []

    def closeEvent(self, e) -> None:
        self.worker.stop()
        self.worker.wait(3000)
        super().closeEvent(e)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--participant", "-p", required=True, help="e.g. p01 (no real names)")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--out", type=Path, default=project_root() / "data")
    ap.add_argument("--save-video", action="store_true", help="DEV ONLY: also save video files")
    a = ap.parse_args(argv)
    if a.save_video:
        print("WARNING: --save-video is on. Video of the participant will be written to disk. "
              "Only use this with explicit consent, and never commit or share these files.",
              file=sys.stderr)
    app = QApplication.instance() or QApplication(sys.argv)
    apply_theme(app)
    w = Collector(a.out, a.participant, a.seconds, a.camera, a.save_video)
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
