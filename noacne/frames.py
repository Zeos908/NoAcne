"""Per-frame landmark data shared by the tracker, replay, collection and tests.

Landmarks are stored the way MediaPipe returns them: x and y normalized to
[0, 1] by image width and height, z roughly in units of image width. Geometry
code converts to pixels using the frame size, so x and y share one scale.

No image data lives here. Clips saved by collect.py contain only these arrays.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Hand:
    landmarks: np.ndarray  # (21, 3) normalized
    handedness: str = "Unknown"  # "Left" | "Right" as reported by MediaPipe
    score: float = 1.0


@dataclass
class FrameData:
    ts: float  # seconds (monotonic for live, relative for clips)
    width: int
    height: int
    face: np.ndarray | None = None  # (478, 3) normalized, or None
    face_stale: bool = False  # True when `face` is reused from an earlier frame
    hands: list[Hand] = field(default_factory=list)
    # Body pose fallback (33 points: x, y, z, visibility), or None. Used only to
    # find hands on top of the head that the hand model misses.
    pose: np.ndarray | None = None

    @property
    def has_face(self) -> bool:
        return self.face is not None


# ---------------------------------------------------------------- serialization

def frames_to_npz(frames: list[FrameData], path: str | Path, meta: dict | None = None) -> None:
    """Save a clip of frames as a compact .npz (landmarks only, never pixels)."""
    n = len(frames)
    ts = np.array([f.ts for f in frames], dtype=np.float64)
    size = np.array([[f.width, f.height] for f in frames], dtype=np.int32).reshape(n, 2)
    face = np.full((n, 478, 3), np.nan, dtype=np.float32)
    face_ok = np.zeros(n, dtype=bool)
    face_stale = np.zeros(n, dtype=bool)
    hands = np.full((n, 2, 21, 3), np.nan, dtype=np.float32)
    hand_ok = np.zeros((n, 2), dtype=bool)
    handed = np.zeros((n, 2), dtype=np.int8)  # 0 unknown, 1 left, 2 right
    pose = np.full((n, 33, 4), np.nan, dtype=np.float32)
    pose_ok = np.zeros(n, dtype=bool)
    for i, f in enumerate(frames):
        if f.pose is not None:
            pose[i] = f.pose
            pose_ok[i] = True
        if f.face is not None:
            face[i] = f.face
            face_ok[i] = True
            face_stale[i] = f.face_stale
        for j, h in enumerate(f.hands[:2]):
            hands[i, j] = h.landmarks
            hand_ok[i, j] = True
            handed[i, j] = {"Left": 1, "Right": 2}.get(h.handedness, 0)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, ts=ts, size=size, face=face, face_ok=face_ok, face_stale=face_stale,
        hands=hands, hand_ok=hand_ok, handed=handed, pose=pose, pose_ok=pose_ok,
        meta=np.array(json.dumps(meta or {})),
    )


def frames_from_npz(path: str | Path) -> tuple[list[FrameData], dict]:
    d = np.load(path, allow_pickle=False)
    names = {0: "Unknown", 1: "Left", 2: "Right"}
    frames = []
    has_pose = "pose_ok" in d  # clips recorded before the pose fallback have none
    for i in range(len(d["ts"])):
        hands = [
            Hand(d["hands"][i, j].copy(), names[int(d["handed"][i, j])])
            for j in range(2) if d["hand_ok"][i, j]
        ]
        frames.append(FrameData(
            ts=float(d["ts"][i]), width=int(d["size"][i, 0]), height=int(d["size"][i, 1]),
            face=d["face"][i].copy() if d["face_ok"][i] else None,
            face_stale=bool(d["face_stale"][i]), hands=hands,
            pose=d["pose"][i].copy() if has_pose and d["pose_ok"][i] else None,
        ))
    meta = json.loads(str(d["meta"])) if "meta" in d else {}
    return frames, meta
