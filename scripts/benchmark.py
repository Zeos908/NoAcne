"""Measure CPU use and per-frame latency of tracking + detection.

    python scripts/benchmark.py --camera 0            # real webcam (use this on Windows)
    python scripts/benchmark.py --image face.jpg      # a still image, no camera

Runs at the idle rate (5 fps) and the active rate (15 fps) and prints the
process CPU usage. CPU % is of ONE core (100% = one core fully busy), as in
psutil. Record the numbers in the README's "Resource use" section.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    import cv2
    import psutil

    from noacne.config import Settings
    from noacne.detector import load_scorer
    from noacne.pipeline import Pipeline
    from noacne.tracker import Tracker

    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=None)
    ap.add_argument("--image", type=Path, default=None)
    ap.add_argument("--seconds", type=float, default=20)
    a = ap.parse_args()
    if a.camera is None and a.image is None:
        ap.error("give --camera N or --image path")

    cap, still = None, None
    if a.camera is not None:
        from noacne.camera import open_camera
        cap = open_camera(a.camera)
        if cap is None:
            sys.exit("could not open camera")
    else:
        still = cv2.resize(cv2.imread(str(a.image)), (640, 480))

    tracker = Tracker()
    pipe = Pipeline(Settings(), scorer=load_scorer(True))
    proc = psutil.Process()
    print(f"scorer: {pipe.scorer.name}   cores: {psutil.cpu_count()}")
    t_mono0 = time.monotonic()
    for fps in (5, 15):
        proc.cpu_percent(None)
        lat, n, t_end = [], 0, time.monotonic() + a.seconds
        while time.monotonic() < t_end:
            t0 = time.monotonic()
            if cap is not None:
                ok, frame = cap.read()
                if not ok:
                    continue
            else:
                frame = still
            fr = tracker.process(frame, time.time(), int((time.monotonic() - t_mono0) * 1000))
            pipe.process(fr)
            lat.append(time.monotonic() - t0)
            n += 1
            time.sleep(max(0.0, 1 / fps - (time.monotonic() - t0)))
        cpu = proc.cpu_percent(None)
        lat.sort()
        print(f"{fps:>2} fps target: {n / a.seconds:5.1f} fps actual, CPU {cpu:5.1f}% of one core, "
              f"latency median {lat[len(lat) // 2] * 1000:.0f} ms, p95 {lat[int(len(lat) * .95)] * 1000:.0f} ms")
    tracker.close()
    if cap is not None:
        cap.release()


if __name__ == "__main__":
    main()
