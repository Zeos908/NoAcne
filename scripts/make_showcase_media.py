"""Render showcase videos and screenshots of NoAcne's Demo mode replaying
synthetic landmark clips (no camera needed).

    python scripts/make_showcase_media.py              # writes docs/media/
    python scripts/make_showcase_media.py --out somewhere

Every frame goes through the real pipeline (features, classifier, contact
rules, alert engine) and is drawn by the real Demo mode window, rendered
offscreen. Each video carries a "Synthetic replay" caption: these are
computer-generated hand and face landmarks, not a person, so they show how
NoAcne works, not how accurate it is on real people. Needs ffmpeg on PATH.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
from PySide6.QtCore import QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QFont, QImage, QPainter  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from noacne.camera import to_qimage  # noqa: E402
from noacne.config import BEHAVIOR_LABELS, Settings, Tuning  # noqa: E402
from noacne.debug_view import LiveView  # noqa: E402
from noacne.detector import load_scorer  # noqa: E402
from noacne.draw import _text, draw_frame, draw_status  # noqa: E402
from noacne.pipeline import Pipeline  # noqa: E402
from noacne.synth import Participant, make_clip  # noqa: E402
from noacne.ui_common import FOREST, IVORY, apply_theme  # noqa: E402

FPS = 30
SIZE = (1280, 640)  # Demo mode window size (16:8, crops nicely to 16:9 in editors)
CAPTION_H = 56
ALERT_SHOW_S = 3.5


def scenes():
    """(file name, caption, mode, [(clip label, seconds, opts)], participant seed)."""
    return [
        ("01_chin_rest_then_picking", "Chin resting stays quiet, then cheek picking alerts",
         "bfrb", [("resting_chin", 12.0, {}), ("picking", 12.0, {"region": 0})], 1),
        ("01s_chin_rest_then_picking_short", "Chin resting stays quiet, then cheek picking alerts",
         "bfrb", [("resting_chin", 4.0, {}), ("picking", 5.8, {"region": 0})], 1),  # ~10 s cut
        ("02_nail_biting", "Fingertips at the lips: nail-biting alert", "bfrb",
         [("none", 2.0, {}), ("nail_biting", 9.0, {})], 3),
        ("03_hair_pulling", "Hand in the hair: hair-pulling alert", "bfrb",
         [("none", 2.0, {}), ("hair", 10.0, {})], 4),
        ("04_glasses_and_eating", "Adjusting glasses and eating: no alerts", "bfrb",
         [("glasses", 8.0, {}), ("eating", 10.0, {})], 5),
        ("05_skin_care_face_touch", "Skin-care mode: fingertips on the face get a gentle nudge", "skin",
         [("none", 2.0, {}), ("picking", 9.0, {"region": 1})], 6),
    ]


def caption(img: QImage, title: str, sub: str) -> None:
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    y = img.height() - CAPTION_H
    p.fillRect(QRectF(0, y, img.width(), CAPTION_H), QColor(FOREST))
    f = QFont(p.font())
    f.setPointSize(15)
    f.setBold(True)
    p.setFont(f)
    p.setPen(QColor(IVORY))
    p.drawText(QRectF(20, y, img.width() - 40, CAPTION_H), Qt.AlignLeft | Qt.AlignVCenter, title)
    f.setPointSize(11)
    f.setBold(False)
    p.setFont(f)
    p.drawText(QRectF(20, y, img.width() - 40, CAPTION_H), Qt.AlignRight | Qt.AlignVCenter, sub)
    p.end()


def to_rgb(img: QImage) -> bytes:
    img = img.convertToFormat(QImage.Format_RGB888)
    w, h = img.width(), img.height()
    arr = np.frombuffer(img.constBits(), np.uint8, count=img.bytesPerLine() * h)
    return arr.reshape(h, img.bytesPerLine())[:, : 3 * w].tobytes()


def render_scene(name, title, mode, parts, seed, out: Path, still_dir: Path) -> list[str]:
    settings = Settings(mode=mode)
    t = Tuning()
    view = LiveView(settings, t, demo=True)
    view.resize(SIZE[0], SIZE[1] - CAPTION_H)
    view.show()
    pipe = Pipeline(settings, t, load_scorer(settings.use_classifier))
    view.set_scorer_name(pipe.scorer.name)

    rng = np.random.default_rng(seed)
    person = Participant.random(f"demo{seed}", rng)
    clips = [(lab, make_clip(lab, person, np.random.default_rng(seed * 100 + i), dur, **opts))
             for i, (lab, dur, opts) in enumerate(parts)]

    W, H = SIZE
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium",
           "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    sub = "Synthetic replay: computer-generated landmarks, no camera"
    alerts, shot_at, alert_until, offset = [], [], -1.0, 0.0
    for label, frames in clips:
        t0 = frames[0].ts
        n_out = int((frames[-1].ts - t0) * FPS)
        fi, last = 0, None
        for k in range(n_out):
            vt = k / FPS
            while fi < len(frames) and frames[fi].ts - t0 <= vt:
                fr = frames[fi]
                fr2 = type(fr)(fr.ts - t0 + offset, fr.width, fr.height, fr.face, fr.face_stale, fr.hands)
                last = pipe.process(fr2)
                for ev in last.events:
                    if ev.kind in ("alert", "escalate"):
                        view.on_event(ev)
                        view._alert_clear.stop()  # cleared on the video's clock instead
                        alert_until = offset + vt + ALERT_SHOW_S
                        alerts.append(ev.behavior)
                        shot_at.append(offset + vt + 0.6)
                fi += 1
            now = offset + vt
            if 0 <= alert_until < now:
                view._show_alert(None)
                alert_until = -1.0
            if last is not None:
                img = np.full((last.frame.height, last.frame.width, 3), 28, np.uint8)
                draw_frame(img, last.frame, last.stats, t.near_thr)
                draw_status(img, last.stats)
                _text(img, f"synthetic: {label.replace('_', ' ')}", (10, last.frame.height - 36),
                      0.6, (120, 255, 120))
                view.on_preview(to_qimage(img), dict(pipe.last_scores), last.stats)
            frame = QImage(W, H, QImage.Format_RGB888)
            frame.fill(QColor(IVORY))
            p = QPainter(frame)
            p.drawPixmap(0, 0, view.grab())
            p.end()
            caption(frame, title, sub)
            enc.stdin.write(to_rgb(frame))
            if shot_at and now >= shot_at[0]:
                frame.save(str(still_dir / f"{name}_alert{len(alerts) - len(shot_at) + 1}.png"))
                shot_at.pop(0)
            elif abs(now - (offset + 4.0)) < 0.5 / FPS and label in ("resting_chin", "glasses", "eating"):
                frame.save(str(still_dir / f"{name}_{label}_quiet.png"))
        offset += frames[-1].ts - t0 + 0.1
    enc.stdin.close()
    enc.wait()
    view.close()
    return alerts


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "docs" / "media")
    a = ap.parse_args(argv)
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg not found on PATH")
    a.out.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication(sys.argv)
    apply_theme(app)
    for name, title, mode, parts, seed in scenes():
        alerts = render_scene(name, title, mode, parts, seed, a.out / f"{name}.mp4", a.out)
        names = [BEHAVIOR_LABELS.get(b, b) for b in alerts] or ["none"]
        print(f"{name}.mp4  alerts: {', '.join(names)}")
    # All scenes back to back, for editors who want one file.
    lst = a.out / "_reel.txt"
    lst.write_text("".join(f"file '{n}.mp4'\n" for n, *_ in scenes()))
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", str(a.out / "00_synthetic_reel.mp4")], check=True)
    lst.unlink()
    print("00_synthetic_reel.mp4  (all scenes)")


if __name__ == "__main__":
    main()
