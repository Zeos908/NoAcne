"""Download the MediaPipe model files into models/ (one-time, ~17 MB).

    python scripts/get_models.py

This is the app's only network access. The files are bundled into the
Windows build, so end users never download anything.
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

MODELS = {
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
    # Optional pose fallback (hands on top of the head); the app runs without it.
    "pose_landmarker_lite.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
}
DEST = Path(__file__).resolve().parent.parent / "models"


def main() -> int:
    DEST.mkdir(exist_ok=True)
    for name, url in MODELS.items():
        out = DEST / name
        if out.exists() and out.stat().st_size > 100_000 and "--force" not in sys.argv:
            print(f"ok   {name} (already present)")
            continue
        print(f"get  {name} …", end=" ", flush=True)
        tmp = out.with_suffix(".part")
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                f.write(r.read())
        except Exception as e:
            print(f"FAILED: {e}")
            return 1
        tmp.replace(out)
        digest = hashlib.sha256(out.read_bytes()).hexdigest()[:12]
        print(f"{out.stat().st_size / 1e6:.1f} MB  sha256 {digest}…")
    return 0


if __name__ == "__main__":
    sys.exit(main())
