"""Turn a video of yourself into a "how NoAcne sees you" clip.

    python scripts/ai_view_video.py my_clip.mp4                  # switch at the halfway point
    python scripts/ai_view_video.py my_clip.mp4 --switch-at 6.5  # switch at 6.5 s
    python scripts/ai_view_video.py my_clip.mp4 --mode skin -o out.mp4
    python scripts/ai_view_video.py my_clip.mp4 --replay         # whole clip, then the same clip as the AI sees it
    python scripts/ai_view_video.py screen.mp4 --region 12,120,1416,820  # screen recording: only that
                                                     # rectangle (the camera picture) is analyzed and replaced

The first part plays your footage as it is. At the switch point NoAcne's
hand and face landmarks fade in over you, then the footage fades away and
only the AI's view is left: the face mesh, the face regions, your hands'
skeletons and live behavior scores, with the alerts NoAcne raises.

Everything after the switch is computed from YOUR video by the same models
and detection pipeline the app uses (MediaPipe hand, face and pose models;
NoAcne's features, classifier, contact rules and alert engine). Nothing is
invented: it is your real movements, as the model measured them.
Needs ffmpeg and ffprobe on PATH. Runs on this computer; nothing is uploaded.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtCore import QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QFont, QImage, QPainter  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from noacne.config import BEHAVIOR_LABELS, Settings, Tuning  # noqa: E402
from noacne.detector import load_scorer  # noqa: E402
from noacne.draw import draw_frame, draw_status  # noqa: E402
from noacne.pipeline import Pipeline  # noqa: E402
from noacne.tracker import Tracker  # noqa: E402
from noacne.ui_common import FOREST, IVORY, OLIVE, SAGE, TEXT, TRACK, apply_theme  # noqa: E402

FPS = 30
MAX_SIDE = 1920  # output long side, pixels
TRACK_W = 800  # default width of the copy the models see (the app's camera is 640)
DRAW_SIDE = 960  # the landmark drawing is made at this size, then scaled up
AI_BG = (27, 38, 28)  # Demo mode's dark green (BGR)
ALERT_S = 3.0
LABEL_S = 4.0
BARS = {"bfrb": ["picking", "nail_biting", "hair"], "skin": ["face_touch"],
        "both": ["picking", "nail_biting", "hair", "face_touch"]}


def probe(path: Path) -> tuple[int, int, float, bool]:
    out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams",
                          "-show_format", str(path)], capture_output=True, text=True, check=True)
    info = json.loads(out.stdout)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    w, h = int(v["width"]), int(v["height"])
    rot = 0
    for sd in v.get("side_data_list", []):
        rot = int(sd.get("rotation", rot) or rot)
    rot = int(v.get("tags", {}).get("rotate", rot) or rot)
    if abs(rot) % 180 == 90:  # phone videos: ffmpeg turns them upright when decoding
        w, h = h, w
    dur = float(info["format"].get("duration") or v.get("duration") or 0)
    audio = any(s["codec_type"] == "audio" for s in info["streams"])
    return w, h, dur, audio


def out_size(w: int, h: int) -> tuple[int, int]:
    k = min(1.0, MAX_SIDE / max(w, h))
    return int(round(w * k / 2)) * 2, int(round(h * k / 2)) * 2


def ai_layers(fr, stats, near_thr, W, H, status=True):
    """(landmarks over black, landmarks over the AI background) at W x H."""
    k = DRAW_SIDE / max(W, H)
    dw, dh = int(round(W * k)), int(round(H * k))
    fr_d = dataclasses.replace(fr, width=dw, height=dh)
    over = np.zeros((dh, dw, 3), np.uint8)
    draw_frame(over, fr_d, stats, near_thr)
    if status:
        draw_status(over, stats)
    over = cv2.resize(over, (W, H), interpolation=cv2.INTER_LINEAR)
    mask = (over.max(axis=2, keepdims=True) > 24).astype(np.float32)
    bg = np.empty_like(over)
    bg[:] = AI_BG
    ai = np.where(mask > 0, over, bg)
    return over, mask, ai


def paint_panel(img: np.ndarray, scores, bars, settings, t, alert, label_a, opacity) -> None:
    """Score bars, the alert pill and the 'what NoAcne sees' label, drawn with Qt."""
    H, W = img.shape[:2]
    q = QImage(img.data, W, H, 3 * W, QImage.Format_BGR888)
    p = QPainter(q)
    p.setRenderHint(QPainter.Antialiasing)
    s = max(W, H) / 1280  # UI scale
    f = QFont(p.font())
    if opacity > 0:
        p.setOpacity(opacity)
        pw, row = 300 * s, 46 * s
        x0, y0 = W - pw - 24 * s, 24 * s
        ph = row * len(bars) + 30 * s + (54 * s if alert else 0)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(IVORY))
        p.drawRoundedRect(QRectF(x0, y0, pw, ph), 12 * s, 12 * s)
        for i, key in enumerate(bars):
            y = y0 + 14 * s + i * row
            v = float(scores.get(key, 0.0))
            thr = settings.threshold(key, t)
            hot = v >= thr
            f.setPixelSize(int(15 * s))
            f.setBold(hot)
            p.setFont(f)
            p.setPen(QColor(TEXT))
            p.drawText(QRectF(x0 + 16 * s, y, pw - 80 * s, 20 * s), Qt.AlignLeft | Qt.AlignVCenter,
                       BEHAVIOR_LABELS.get(key, key))
            p.drawText(QRectF(x0 + pw - 70 * s, y, 54 * s, 20 * s), Qt.AlignRight | Qt.AlignVCenter, f"{v:.2f}")
            tw = pw - 32 * s
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(TRACK))
            p.drawRoundedRect(QRectF(x0 + 16 * s, y + 22 * s, tw, 12 * s), 6 * s, 6 * s)
            p.setBrush(QColor(FOREST if hot else SAGE))
            p.drawRoundedRect(QRectF(x0 + 16 * s, y + 22 * s, max(0.0, min(1.0, v)) * tw, 12 * s), 6 * s, 6 * s)
            p.setPen(QColor(TEXT))
            xt = x0 + 16 * s + thr * tw
            p.drawLine(int(xt), int(y + 19 * s), int(xt), int(y + 37 * s))
        if alert:
            y = y0 + 14 * s + len(bars) * row + 4 * s
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(FOREST))
            p.drawRoundedRect(QRectF(x0 + 16 * s, y, pw - 32 * s, 40 * s), 8 * s, 8 * s)
            f.setPixelSize(int(18 * s))
            f.setBold(True)
            p.setFont(f)
            p.setPen(QColor(IVORY))
            p.drawText(QRectF(x0 + 16 * s, y, pw - 32 * s, 40 * s), Qt.AlignCenter,
                       f"Alert: {BEHAVIOR_LABELS.get(alert, alert)}")
    if label_a > 0:
        p.setOpacity(label_a)
        bh = 64 * s
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(OLIVE))
        p.drawRoundedRect(QRectF(24 * s, H - bh - 24 * s, 560 * s, bh), 10 * s, 10 * s)
        f.setPixelSize(int(22 * s))
        f.setBold(True)
        p.setFont(f)
        p.setPen(QColor(TEXT))
        p.drawText(QRectF(44 * s, H - bh - 24 * s, 520 * s, bh * 0.6), Qt.AlignLeft | Qt.AlignBottom,
                   "What NoAcne sees")
        f.setPixelSize(int(14 * s))
        f.setBold(False)
        p.setFont(f)
        p.drawText(QRectF(44 * s, H - bh * 0.4 - 24 * s, 520 * s, bh * 0.4), Qt.AlignLeft | Qt.AlignTop,
                   "478 face points and 21 per hand, measured on this computer")
    p.end()


def smooth(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path)
    ap.add_argument("-o", "--output", type=Path, default=None)
    ap.add_argument("--switch-at", type=float, default=None, help="seconds (default: halfway)")
    ap.add_argument("--transition", type=float, default=1.6, help="seconds for the fade")
    ap.add_argument("--mode", choices=("bfrb", "skin", "both"), default="both",
                    help="which behaviors to score (as in Settings)")
    ap.add_argument("--no-panel", action="store_true", help="hide the score bars")
    ap.add_argument("--region", default=None, metavar="X,Y,W,H",
                    help="only analyze and replace this rectangle (pixels of the input), e.g. the camera "
                         "picture in a screen recording of Demo mode; the rest stays as recorded")
    ap.add_argument("--hand-confidence", type=float, default=0.5,
                    help="hand model confidence (the app uses 0.5); lower, e.g. 0.15, for screen "
                         "recordings, where the app's drawn lines cover the hand")
    ap.add_argument("--track-width", type=int, default=TRACK_W,
                    help="width of the copy the hand and face models see; try 720-1280 if a hand is missed")
    ap.add_argument("--replay", action="store_true",
                    help="play the whole clip, then the SAME clip again as the AI sees it")
    a = ap.parse_args(argv)
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise SystemExit(f"{tool} not found on PATH")
    out = a.output or a.input.with_name(a.input.stem + "_ai_view.mp4")
    w0, h0, dur, audio = probe(a.input)
    W, H = out_size(w0, h0)
    S = a.switch_at if a.switch_at is not None else dur / 2
    if a.replay:
        S = 0.0  # the AI pass starts at the clip's beginning
    rx, ry, RW, RH = 0, 0, W, H
    if a.region:
        if a.replay:
            raise SystemExit("--region and --replay can't be combined")
        k = W / w0
        rx, ry, rw, rh = (int(round(float(v) * k)) for v in a.region.split(","))
        RW, RH = min(rw, W - rx) // 2 * 2, min(rh, H - ry) // 2 * 2
        a.no_panel = True  # the recording already shows the app's own scores
    T = max(0.2, a.transition)
    print(f"{a.input.name}: {w0}x{h0}, {dur:.1f} s -> {out.name} {W}x{H}, switching at {S:.1f} s")

    app = QApplication.instance() or QApplication(sys.argv)
    apply_theme(app)
    settings, t = Settings(mode=a.mode), Tuning()
    pipe = Pipeline(settings, t, load_scorer(settings.use_classifier))
    tracker = Tracker(hand_conf=a.hand_confidence)
    bars = BARS[a.mode]

    dec = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", str(a.input), "-vf",
                            f"fps={FPS},scale={W}:{H}", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"],
                           stdout=subprocess.PIPE)
    enc_cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-"]
    if audio and a.replay:  # the clip's sound twice, so the chime lines up again
        enc_cmd += ["-i", str(a.input), "-filter_complex", "[1:a]asplit[x][y];[x][y]concat=n=2:v=0:a=1[a]",
                    "-map", "0:v", "-map", "[a]", "-c:a", "aac", "-b:a", "160k", "-shortest"]
    elif audio:
        enc_cmd += ["-i", str(a.input), "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "160k", "-shortest"]
    enc_cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(out)]
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)

    n, alerts, alert, alert_until, faces, hands_n = 0, [], None, -1.0, 0, 0
    kept = []  # --replay: what the model measured on each frame, for the second pass
    last_real = None
    try:
        while True:
            buf = dec.stdout.read(W * H * 3)
            if len(buf) < W * H * 3:
                break
            full = np.frombuffer(buf, np.uint8).reshape(H, W, 3).copy()
            real = np.ascontiguousarray(full[ry:ry + RH, rx:rx + RW])
            ts = n / FPS
            small = cv2.resize(real, (a.track_width, int(round(a.track_width * RH / RW))), interpolation=cv2.INTER_AREA)
            fr = tracker.process(small, ts, int(ts * 1000))
            fr = dataclasses.replace(fr, width=RW, height=RH)  # landmarks are normalized
            res = pipe.process(fr)
            faces += fr.face is not None
            hands_n += bool(fr.hands)
            for ev in res.events:
                if ev.kind in ("alert", "escalate"):
                    alert, alert_until = ev.behavior, ts + ALERT_S
                    alerts.append((round(ts, 1), ev.behavior))
            if ts > alert_until:
                alert = None

            if a.replay:
                kept.append((res.frame, res.stats, dict(pipe.last_scores), alert))
                last_real = real
                enc.stdin.write(real.tobytes())
                n += 1
                continue
            u = ts - S
            if u < 0:
                frame = real
            else:
                # With --region the recording's own sidebar shows the live scores, so the
                # drawing carries only landmarks (no second status readout to disagree with it).
                over, mask, ai = ai_layers(res.frame, res.stats, t.near_thr, RW, RH, status=not a.region)
                a1 = smooth(u / (T / 2))  # landmarks fade in over the footage
                a2 = smooth((u - T / 2) / (T / 2))  # then the footage fades out
                with_marks = real * (1 - mask * a1) + over * (mask * a1)
                frame = (with_marks * (1 - a2) + ai * a2).astype(np.uint8)
                frame = np.ascontiguousarray(frame)
                paint_panel(frame, dict(pipe.last_scores), bars, settings, t,
                            alert, smooth((LABEL_S - (u - T)) / 0.5) * a1 if u < T + LABEL_S else 0.0,
                            0.0 if a.no_panel else a2)
            if a.region:
                full[ry:ry + RH, rx:rx + RW] = frame
                frame = full
            enc.stdin.write(frame.tobytes())
            n += 1
        for i, (fr, st, scores, al) in enumerate(kept):  # --replay second pass
            u = i / FPS
            over, mask, ai = ai_layers(fr, st, t.near_thr, W, H)
            a2 = smooth(u / T)  # the last real frame fades into the AI's view of the first
            frame = np.ascontiguousarray((last_real * (1 - a2) + ai * a2).astype(np.uint8)) if a2 < 1 else ai
            paint_panel(frame, scores, bars, settings, t, al,
                        smooth((LABEL_S - u) / 0.5) * a2 if u < LABEL_S else 0.0,
                        0.0 if a.no_panel else a2)
            enc.stdin.write(frame.tobytes())
    finally:
        enc.stdin.close()
        enc.wait()
        dec.wait()
        tracker.close()
    print(f"wrote {out}  ({n / FPS:.1f} s, face found in {100 * faces / max(n, 1):.0f}% "
          f"of frames, a hand in {100 * hands_n / max(n, 1):.0f}%)")
    print("alerts: " + (", ".join(f"{b} at {s}s" for s, b in alerts) if alerts else "none"))


if __name__ == "__main__":
    main()
