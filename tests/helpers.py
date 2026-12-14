"""Synthetic landmark builders for unit tests."""
import numpy as np

from noacne.frames import FrameData, Hand
from noacne.synth import face_template, hand_pose, place_hand

W, H = 640, 480


def face_px(center=(320, 240), fw=160.0, roll_deg=0.0):
    uv = face_template()[:, :2]
    a = np.deg2rad(roll_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return uv @ rot.T * fw + np.array(center), rot


def uv_to_px(uv, center=(320, 240), fw=160.0, roll_deg=0.0):
    a = np.deg2rad(roll_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return np.asarray(uv) @ rot.T * fw + np.array(center)


def norm(px, z=None):
    z = np.zeros(len(px)) if z is None else z
    return np.c_[px[:, 0] / W, px[:, 1] / H, z].astype(np.float32)


def frame_with_tip_at(uv, ts=0.0, center=(320, 240), fw=160.0, roll_deg=0.0,
                      pose=None, anchor=8, face=True):
    """A face plus one hand whose `anchor` landmark sits at face-local `uv`."""
    fpx, _ = face_px(center, fw, roll_deg)
    pose = hand_pose({"index": 0.1, "middle": 0.8, "ring": 0.8, "pinky": 0.8}, thumb="tuck") if pose is None else pose
    target = uv_to_px(uv, center, fw, roll_deg)
    hpx = place_hand(pose, anchor, target, -np.pi / 2 + np.deg2rad(roll_deg), fw * 0.65, False)
    return FrameData(ts, W, H, norm(fpx) if face else None, False, [Hand(norm(hpx[:, :2]), "Right")])


def frame_no_hand(ts=0.0, center=(320, 240), fw=160.0):
    fpx, _ = face_px(center, fw)
    return FrameData(ts, W, H, norm(fpx), False, [])
