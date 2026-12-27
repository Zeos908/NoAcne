"""MediaPipe hand + face landmarkers (plus an optional pose fallback) -> FrameData."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .config import models_dir
from .frames import FrameData, Hand

log = logging.getLogger(__name__)

HAND_MODEL = "hand_landmarker.task"
FACE_MODEL = "face_landmarker.task"
POSE_MODEL = "pose_landmarker_lite.task"  # optional: hands on top of the head


class ModelsMissing(RuntimeError):
    pass


def model_paths() -> tuple[Path, Path]:
    d = models_dir()
    hand, face = d / HAND_MODEL, d / FACE_MODEL
    missing = [p.name for p in (hand, face) if not p.exists()]
    if missing:
        raise ModelsMissing(
            f"Missing model files in {d}: {', '.join(missing)}. "
            "Run: python scripts/get_models.py")
    return hand, face


class Tracker:
    """Runs the landmarkers in VIDEO mode. Not thread-safe: one per thread.

    The pose model is a fallback for hands the hand model misses, mainly both
    hands on top of the head (the camera sees forearms and the backs of the
    hands). To save CPU it runs only while fewer than two hands and a face are
    found, at most every `pose_interval_s`, and its last result is reused for
    up to `pose_hold_s`."""

    def __init__(self, pose: bool = True, pose_interval_s: float = 0.4, pose_hold_s: float = 0.6,
                 hand_conf: float = 0.5):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        hand_path, face_path = model_paths()
        mode = vision.RunningMode.VIDEO
        self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(hand_path)),
            running_mode=mode, num_hands=2,
            min_hand_detection_confidence=hand_conf, min_hand_presence_confidence=hand_conf,
            min_tracking_confidence=hand_conf))
        self.face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(face_path)),
            running_mode=mode, num_faces=1,
            min_face_detection_confidence=0.5, min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5))
        self.pose = None
        self.pose_enabled = pose
        self.pose_interval_s, self.pose_hold_s = pose_interval_s, pose_hold_s
        self._pose_ts = -1e9
        self._pose_last: np.ndarray | None = None
        pose_path = models_dir() / POSE_MODEL
        if pose_path.exists():
            try:
                self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(pose_path)),
                    running_mode=mode, num_poses=1,
                    min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5,
                    min_tracking_confidence=0.5))
            except Exception:
                log.warning("pose model could not be loaded; hands on the head may be missed",
                            exc_info=True)
        else:
            log.info("no %s: pose fallback off (run scripts/get_models.py)", POSE_MODEL)
        self._last_ms = -1

    def process(self, frame_bgr: np.ndarray, ts: float, ts_ms: int) -> FrameData:
        """`ts` is the wall-clock time stored with the frame; `ts_ms` is a
        monotonic millisecond counter for MediaPipe (must strictly increase)."""
        import cv2
        if ts_ms <= self._last_ms:
            ts_ms = self._last_ms + 1
        self._last_ms = ts_ms
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        fr = FrameData(ts=ts, width=w, height=h)
        fres = self.face.detect_for_video(image, ts_ms)
        if fres.face_landmarks:
            fr.face = np.array([[p.x, p.y, p.z] for p in fres.face_landmarks[0]], dtype=np.float32)
        hres = self.hands.detect_for_video(image, ts_ms)
        for lms, hd in zip(hres.hand_landmarks, hres.handedness):
            arr = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
            cat = hd[0] if hd else None
            fr.hands.append(Hand(arr, cat.category_name if cat else "Unknown",
                                 float(cat.score) if cat else 0.0))
        if self.pose is not None and self.pose_enabled and fr.face is not None and len(fr.hands) < 2:
            if ts - self._pose_ts >= self.pose_interval_s:
                self._pose_ts = ts
                pres = self.pose.detect_for_video(image, ts_ms)
                self._pose_last = (np.array([[p.x, p.y, p.z, p.visibility or 0.0]
                                             for p in pres.pose_landmarks[0]], dtype=np.float32)
                                   if pres.pose_landmarks else None)
            if self._pose_last is not None and ts - self._pose_ts <= self.pose_hold_s:
                fr.pose = self._pose_last
        return fr

    def close(self) -> None:
        for lm in (self.hands, self.face, self.pose):
            if lm is None:
                continue
            try:
                lm.close()
            except Exception:
                pass
