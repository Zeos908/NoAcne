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
# fingertip -> (finger base, joints between base and tip)
FINGER_CHAIN = {4: (2, (3,)), 8: (5, (6, 7)), 12: (9, (10, 11)), 16: (13, (14, 15)), 20: (17, (18, 19))}
CURLED_RATIO = 0.65  # tip-to-base distance / finger length below this = curled finger
BEHIND_TOL = 0.03  # face widths a knuckle must be closer than its fingertip
Z_BEHIND_TOL = 0.05  # face widths a knuckle must be further from the camera than its tip (noisier)

# Body pose hand points (wrist, pinky, index, thumb) per side. Rough, but they
# exist when the hand model misses a hand that is on top of the head.
POSE_HANDS = ((15, 17, 19, 21), (16, 18, 20, 22))
POSE_WRISTS = (15, 16)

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

    def depth(self, pt_px) -> float:
        """Signed distance to the head outline in face widths: positive inside,
        negative outside. Higher = closer to (or further into) the face."""
        return cv2.pointPolygonTest(self.hull, (float(pt_px[0]), float(pt_px[1])), True) / self.face_width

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
    pose_hair: bool = False  # hair contact found only by the body pose fallback


def hand_metrics(hand_px: np.ndarray, hidden: set[int] = frozenset()) -> tuple[float, float, float]:
    """(hand size px, pinch, openness) for one hand in pixels. A curled
    fingertip behind its knuckle (`hidden`) can't be pinching: the thumb next
    to a curled index finger is a fist, not a pinch."""
    size = float(np.linalg.norm(hand_px[MIDDLE_MCP] - hand_px[WRIST]))
    size = max(size, 1e-6)
    pairs = [t for t in (INDEX_TIP, MIDDLE_TIP) if t not in hidden and THUMB_TIP not in hidden]
    pinch = (min(np.linalg.norm(hand_px[THUMB_TIP] - hand_px[t]) for t in pairs) / size
             if pairs else np.nan)
    tips = hand_px[list(FINGERTIPS)]
    openness = float(np.mean(np.linalg.norm(tips - hand_px[WRIST], axis=1))) / size
    return size, float(pinch), openness


def _poly_dist(poly: np.ndarray, pt, scale: float) -> float:
    """Distance from a point to a polygon, / scale (0 inside)."""
    sd = cv2.pointPolygonTest(poly, (float(pt[0]), float(pt[1])), True)
    return max(0.0, -sd) / scale


LIP_SPAN_FRAC = 0.85  # share of the mouth's half-width that counts as "on the lips"


def _on_lips(ff: FaceFrame, p: np.ndarray, thr: float) -> bool:
    lips = ff.mesh_px[list(LIPS_OUTLINE)].astype(np.float32).reshape(-1, 1, 2)
    return _poly_dist(lips, p, ff.face_width) <= thr


def lip_contact(ff: FaceFrame, hpx: np.ndarray, tip_thr: float = 0.06,
                knuckle_thr: float = 0.08, h3: np.ndarray | None = None) -> tuple[bool, bool]:
    """Nail-biting cues: (a fingertip on or within tip_thr of the lips,
    a knuckle within knuckle_thr of the upper lip). Thresholds in face widths."""
    # Only between the mouth corners: a hand picking at the cheek often sits
    # just beside the corner, which isn't "on the lips".
    corners_u = ff.to_local(ff.mesh_px[[LIPS_UPPER_OUTER[0], LIPS_UPPER_OUTER[-1]]])[:, 0]
    half = LIP_SPAN_FRAC * float(np.max(np.abs(corners_u)))
    u = ff.to_local(hpx)[:, 0]
    lips = ff.mesh_px[list(LIPS_OUTLINE)].astype(np.float32).reshape(-1, 1, 2)
    hidden: set[int] = set()
    if h3 is not None:  # curled fingertips behind their own knuckles don't count
        hidden = hidden_tips(h3, lambda i: cv2.pointPolygonTest(
            lips, (float(hpx[i][0]), float(hpx[i][1])), True) / ff.face_width,
            z_tol_px=Z_BEHIND_TOL * ff.face_width)
        # ... except the thumb. Biting the thumbnail bends the thumb with its
        # base deep in the palm, so its knuckles sit behind the tip and often
        # lower, and the hand hides it from the camera. At the lips the thumb
        # tip is the part that bites.
        hidden.discard(THUMB_TIP)
    tip = any(i not in hidden and abs(u[i]) <= half
              and _poly_dist(lips, hpx[i], ff.face_width) <= tip_thr for i in FINGERTIPS)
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


def _pose_hair(st: FrameStats, ff: FaceFrame, frame: FrameData, margin: float) -> None:
    """Hands on the head that the hand model missed, from the body pose."""
    pose_px = to_pixels(frame.pose, frame.width, frame.height)
    wrists = [to_pixels(h.landmarks, frame.width, frame.height)[WRIST] for h in frame.hands]
    for side, wrist in zip(POSE_HANDS, POSE_WRISTS):
        # Skip a side whose hand the hand model already found (checked above).
        if any(np.linalg.norm(w - pose_px[wrist]) < 0.4 * ff.face_width for w in wrists):
            continue
        if hair_contact(ff, pose_px[list(side)], margin):
            st.hair_contact = st.pose_hair = True
            return


def hand_3d(hand_lm: np.ndarray, width: int, height: int) -> np.ndarray:
    """Hand landmarks in pixels, with MediaPipe's z on the same scale as x."""
    return np.c_[hand_lm[:, 0] * width, hand_lm[:, 1] * height, hand_lm[:, 2] * width]


def hidden_tips(h3: np.ndarray, closeness, tol: float = BEHIND_TOL,
                z_tol_px: float | None = None) -> set[int]:
    """Fingertips that aren't the part touching: the finger is curled and one
    of its own knuckles sits between the tip and the face. Example: a fist
    under the chin, where the knuckles rest on the chin and the curled
    fingertips only look close in the 2D picture.

    "Between" is checked two ways:
      * in the picture: a knuckle is closer to the face (or lips) than the tip;
        `closeness(i)` = how close point i is, higher = closer, in units of `tol`
      * in depth (z_tol_px given): a knuckle is further from the camera than the
        tip, i.e. the tip curls toward the camera in front of the face, which is
        behind the hand
    """
    hidden = set()
    for tip, (base, joints) in FINGER_CHAIN.items():
        chain = [base, *joints, tip]
        length = sum(np.linalg.norm(h3[a] - h3[b]) for a, b in zip(chain, chain[1:]))
        if length <= 0 or np.linalg.norm(h3[tip] - h3[base]) / length >= CURLED_RATIO:
            continue  # straight or only slightly bent: the tip can be touching
        c_tip = closeness(tip)
        knuckles = (base, *joints)
        if any(closeness(j) > c_tip + tol for j in knuckles):
            hidden.add(tip)
        elif z_tol_px is not None and any(h3[j, 2] > h3[tip, 2] + z_tol_px for j in knuckles):
            hidden.add(tip)
    return hidden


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
        h3 = hand_3d(hand.landmarks, frame.width, frame.height)
        tip, knuckle = lip_contact(ff, hpx, lip_tip_thr, knuckle_lip_thr, h3)
        st.lip_tip_contact = st.lip_tip_contact or tip
        st.lip_contact = st.lip_contact or tip or knuckle
        st.hair_contact = st.hair_contact or hair_contact(ff, hpx, hair_margin)
        # A curled fingertip behind its own knuckle isn't touching (fist under
        # the chin): treat it as out of reach for the "near" measurements.
        hidden = hidden_tips(h3, lambda i: ff.depth(hpx[i]), z_tol_px=Z_BEHIND_TOL * ff.face_width)
        if tip and THUMB_TIP in hidden and _on_lips(ff, hpx[THUMB_TIP], lip_tip_thr):
            hidden.discard(THUMB_TIP)  # thumbnail biting (see lip_contact)
        dists = np.array([DIST_CAP if i in hidden else ff.distance(hpx[i]) for i in FINGERTIPS])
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
            best = (float(dists[k]), hpx, FINGERTIPS[k], dists, hidden)
    if frame.pose is not None and not st.hair_contact:
        _pose_hair(st, ff, frame, hair_margin)
    if best is None:
        return st
    d, hpx, tip_idx, dists, hidden = best
    size, pinch, openness = hand_metrics(hpx, hidden)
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
