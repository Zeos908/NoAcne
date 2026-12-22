"""Face coordinate frame, face regions, and per-frame hand-to-face measurements.

Face-local coordinates ("u, v"):
  * origin at the nose tip (landmark 1)
  * u axis along the eye line, from landmark 33 to landmark 263. Positive u
    points toward the person's LEFT side whether or not the image is mirrored,
    because it is defined by landmark identity, not by screen direction.
  * v axis perpendicular to it, pointing down toward the chin
  * one unit = face width (distance from landmark 234 to 454)

Landmark indices were checked against a real FaceLandmarker detection
(see tests/test_geometry.py for the template they produce):
  1 nose tip, 10 forehead top, 152 chin, 13/14 inner lips, 33/263 outer eye
  corners, 168 nose bridge, 234/454 left/right face edges.

Approximate template positions (u, v): forehead top (0, -0.68), eye corners
(+-0.31, -0.29), face edges (+-0.50, -0.14), inner lips (0, 0.17..0.26),
chin (0, 0.62).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .frames import FrameData

NOSE_TIP, FOREHEAD_TOP, CHIN = 1, 10, 152
LIP_UPPER, LIP_LOWER = 13, 14
EYE_A, EYE_B = 33, 263  # outer eye corners (person's right, person's left)
EDGE_A, EDGE_B = 234, 454
NOSE_BRIDGE = 168

FINGERTIPS = (4, 8, 12, 16, 20)
# Finger joints ("knuckles"): thumb MCP/IP and each finger's MCP, PIP and DIP.
KNUCKLES = (2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19)

# MediaPipe face mesh lip contours (checked against the template: upper lip
# v ~0.12-0.17, lower lip v ~0.19-0.33).
LIPS_UPPER_OUTER = (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291)
LIPS_LOWER_OUTER = (146, 91, 181, 84, 17, 314, 405, 321, 375)
LIPS_UPPER_INNER = (78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308)
LIPS_OUTLINE = LIPS_UPPER_OUTER + tuple(reversed(LIPS_LOWER_OUTER))  # both lips
UPPER_LIP = LIPS_UPPER_OUTER + tuple(reversed(LIPS_UPPER_INNER))  # upper lip only
WRIST, MIDDLE_MCP = 0, 9
THUMB_TIP, INDEX_TIP, MIDDLE_TIP = 4, 8, 12

REGIONS = (
    "forehead", "eyebrows", "left_cheek", "right_cheek", "nose",
    "mouth", "chin", "jaw", "hairline_scalp",
)

DIST_CAP = 3.0  # distances are capped (in face widths) so "no hand" is finite


# --------------------------------------------------------------------- frames

@dataclass
class FaceFrame:
    origin: np.ndarray  # (2,) pixels
    rot: np.ndarray  # (2, 2) image -> local rotation
    face_width: float  # pixels
    hull: np.ndarray  # (K, 1, 2) float32 head outline (face mesh + scalp), pixels
    mesh_px: np.ndarray  # (478, 2) pixels

    def to_local(self, pts_px: np.ndarray) -> np.ndarray:
        return ((np.asarray(pts_px, dtype=np.float64) - self.origin) @ self.rot.T) / self.face_width

    def to_image(self, pts_uv: np.ndarray) -> np.ndarray:
        return (np.asarray(pts_uv, dtype=np.float64) * self.face_width) @ self.rot + self.origin

    def distance(self, pt_px) -> float:
        """2D distance from a point to the head outline, in face widths (0 if inside)."""
        sd = cv2.pointPolygonTest(self.hull, (float(pt_px[0]), float(pt_px[1])), True)
        return min(DIST_CAP, max(0.0, -sd) / self.face_width)


# Scalp: the upper half of an ellipse above the face mesh, in face-local units.
# It lets fingertips in the hair count as "near" even though the face mesh
# stops at the hairline.  (tune)
_SCALP_CENTER_V, _SCALP_A, _SCALP_B = -0.40, 0.60, 0.90
_t = np.linspace(np.pi, 2 * np.pi, 13)
SCALP_ARC_UV = np.c_[_SCALP_A * np.cos(_t), _SCALP_CENTER_V + _SCALP_B * np.sin(_t)]


def to_pixels(lm: np.ndarray, width: int, height: int) -> np.ndarray:
    return np.c_[lm[:, 0] * width, lm[:, 1] * height]


def face_frame(face_lm: np.ndarray, width: int, height: int) -> FaceFrame | None:
    px = to_pixels(face_lm, width, height)
    fw = float(np.linalg.norm(px[EDGE_B] - px[EDGE_A]))
    if not np.isfinite(fw) or fw < 5:
        return None
    e = px[EYE_B] - px[EYE_A]
    a = np.arctan2(e[1], e[0])
    c, s = np.cos(-a), np.sin(-a)
    rot = np.array([[c, -s], [s, c]])
    ff = FaceFrame(px[NOSE_TIP].copy(), rot, fw, None, px)  # type: ignore[arg-type]
    scalp_px = ff.to_image(SCALP_ARC_UV)
    pts = np.vstack([px, scalp_px]).astype(np.float32)
    ff.hull = cv2.convexHull(pts)
    return ff


# -------------------------------------------------------------------- regions

def region_of(u: float, v: float) -> str:
    """Classify a face-local point into one of REGIONS. (tune boundaries)"""
    au = abs(u)
    if v < -0.70 or (au >= 0.50 and v < -0.15):
        return "hairline_scalp"
    if v < -0.42:
        return "forehead"
    if v < -0.22:
        return "eyebrows"
    side = "left_cheek" if u > 0 else "right_cheek"
    if v < 0.08:
        return "nose" if au < 0.13 else side
    if v < 0.36:
        if au < 0.24:
            return "mouth"
        return side if au < 0.40 else "jaw"
    return "chin" if au < 0.26 else "jaw"


def is_glasses_zone(u: float, v: float) -> bool:
    """Nose bridge or temples, where people adjust glasses."""
    bridge = (u * u + (v + 0.30) ** 2) ** 0.5 < 0.12
    temple = abs(u) > 0.40 and -0.45 < v < -0.12
    return bridge or temple


# ------------------------------------------------------------ per-frame stats

@dataclass
class FrameStats:
    ts: float
    valid: bool  # a face frame was available
    face_stale: bool = False
    min_dist: float = DIST_CAP  # closest fingertip to head outline, face widths
    tip_uv: tuple[float, float] | None = None  # closest fingertip, face-local
    region: str | None = None  # region of the closest fingertip
    hands_near: int = 0
    tips_near: int = 0  # fingertips of the closest hand within NEAR threshold
    pinch: float = np.nan  # thumb tip to index/middle tip, / hand size
    openness: float = np.nan  # mean fingertip-to-wrist, / hand size
    hand_scale: float = np.nan  # hand size / face width (weak depth cue)
    wrist_uv: tuple[float, float] | None = None
    near: bool = False
    # Direct contact rules (any hand):
    lip_contact: bool = False  # a fingertip on the lips, or a knuckle at the upper lip
    lip_tip_contact: bool = False  # the fingertip part of lip_contact
    hair_contact: bool = False  # any part of a hand in the hair


def hand_metrics(hand_px: np.ndarray) -> tuple[float, float, float]:
    """(hand size px, pinch, openness) for one hand in pixels."""
    size = float(np.linalg.norm(hand_px[MIDDLE_MCP] - hand_px[WRIST]))
    size = max(size, 1e-6)
    pinch = min(
        np.linalg.norm(hand_px[THUMB_TIP] - hand_px[INDEX_TIP]),
        np.linalg.norm(hand_px[THUMB_TIP] - hand_px[MIDDLE_TIP]),
    ) / size
    tips = hand_px[list(FINGERTIPS)]
    openness = float(np.mean(np.linalg.norm(tips - hand_px[WRIST], axis=1))) / size
    return size, float(pinch), openness


def _poly_dist(poly: np.ndarray, pt, scale: float) -> float:
    """Distance from a point to a polygon, / scale (0 inside)."""
    sd = cv2.pointPolygonTest(poly, (float(pt[0]), float(pt[1])), True)
    return max(0.0, -sd) / scale


LIP_SPAN_FRAC = 0.85  # share of the mouth's half-width that counts as "on the lips"


def lip_contact(ff: FaceFrame, hpx: np.ndarray, tip_thr: float = 0.06,
                knuckle_thr: float = 0.08) -> tuple[bool, bool]:
    """Nail-biting cues: (a fingertip on or within tip_thr of the lips,
    a knuckle within knuckle_thr of the upper lip). Thresholds in face widths."""
    # Only between the mouth corners: a hand picking at the cheek often sits
    # just beside the corner, which isn't "on the lips".
    corners_u = ff.to_local(ff.mesh_px[[LIPS_UPPER_OUTER[0], LIPS_UPPER_OUTER[-1]]])[:, 0]
    half = LIP_SPAN_FRAC * float(np.max(np.abs(corners_u)))
    u = ff.to_local(hpx)[:, 0]
    lips = ff.mesh_px[list(LIPS_OUTLINE)].astype(np.float32).reshape(-1, 1, 2)
    tip = any(abs(u[i]) <= half and _poly_dist(lips, hpx[i], ff.face_width) <= tip_thr
              for i in FINGERTIPS)
    upper = ff.mesh_px[list(UPPER_LIP)].astype(np.float32).reshape(-1, 1, 2)
    knuckle = any(abs(u[i]) <= half and _poly_dist(upper, hpx[i], ff.face_width) <= knuckle_thr
                  for i in KNUCKLES)
    return tip, knuckle


# Outside the estimated head outline, hand points count as "in the hair" only
# above this height (face-local v), i.e. above the top of the ears, so a hand
# at the ear (phone call) or on the cheek doesn't count.
HAIR_OUTSIDE_MAX_V = -0.30


def hair_contact(ff: FaceFrame, hpx: np.ndarray, margin: float = 0.35) -> bool:
    """Hair-pulling cue: any of the 21 hand points in the hair area (scalp,
    hairline, and the sides of the head above the ears), or up to `margin`
    face widths outside the estimated head outline above the ears, because
    thick or curly hair sticks out well past it."""
    uv = ff.to_local(hpx)
    for p, (u, v) in zip(hpx, uv):
        if region_of(u, v) != "hairline_scalp":
            continue
        d = ff.distance(p)
        if d == 0.0 or (d <= margin and v < HAIR_OUTSIDE_MAX_V):
            return True
    return False


def frame_stats(frame: FrameData, near_thr: float = 0.15, lip_tip_thr: float = 0.06,
                knuckle_lip_thr: float = 0.08, hair_margin: float = 0.35) -> FrameStats:
    """Measure hands relative to the face for one frame."""
    if frame.face is None:
        return FrameStats(frame.ts, valid=False)
    ff = face_frame(frame.face, frame.width, frame.height)
    if ff is None:
        return FrameStats(frame.ts, valid=False)
    st = FrameStats(frame.ts, valid=True, face_stale=frame.face_stale)
    best = None
    for hand in frame.hands:
        hpx = to_pixels(hand.landmarks, frame.width, frame.height)
        tip, knuckle = lip_contact(ff, hpx, lip_tip_thr, knuckle_lip_thr)
        st.lip_tip_contact = st.lip_tip_contact or tip
        st.lip_contact = st.lip_contact or tip or knuckle
        st.hair_contact = st.hair_contact or hair_contact(ff, hpx, hair_margin)
        dists = np.array([ff.distance(hpx[i]) for i in FINGERTIPS])
        k = int(np.argmin(dists))
        touching = np.flatnonzero(dists < near_thr)
        if len(touching) > 1:
            # Several fingertips "touch" in 2D (often all at distance 0 inside
            # the outline). The active one is usually the most extended finger.
            reach = [np.linalg.norm(hpx[FINGERTIPS[j]] - hpx[WRIST]) for j in touching]
            k = int(touching[int(np.argmax(reach))])
        if dists[k] < near_thr:
            st.hands_near += 1
        if best is None or dists[k] < best[0]:
            best = (float(dists[k]), hpx, FINGERTIPS[k], dists)
    if best is None:
        return st
    d, hpx, tip_idx, dists = best
    size, pinch, openness = hand_metrics(hpx)
    tip_uv = ff.to_local(hpx[tip_idx][None])[0]
    wrist_uv = ff.to_local(hpx[WRIST][None])[0]
    st.min_dist = d
    st.tip_uv = (float(tip_uv[0]), float(tip_uv[1]))
    st.wrist_uv = (float(wrist_uv[0]), float(wrist_uv[1]))
    st.region = region_of(*st.tip_uv)
    st.tips_near = int(np.sum(dists < near_thr))
    st.pinch = pinch
    st.openness = openness
    st.hand_scale = size / ff.face_width
    st.near = d < near_thr
    return st
