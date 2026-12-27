"""OpenCV drawing helpers for the debug view, demo mode and collect tool."""
from __future__ import annotations

import cv2
import numpy as np

from .frames import FrameData
from .geometry import FINGERTIPS, REGIONS, FrameStats, face_frame, region_of, to_pixels

REGION_COLORS = {  # BGR, soft and distinguishable
    "forehead": (200, 170, 90), "eyebrows": (220, 130, 160), "left_cheek": (120, 200, 120),
    "right_cheek": (90, 200, 200), "nose": (80, 160, 240), "mouth": (110, 110, 240),
    "chin": (200, 110, 200), "jaw": (170, 170, 170), "hairline_scalp": (60, 200, 255),
}
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9),
              (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
              (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]

_REGION_CACHE: dict[int, list[str]] = {}


def _mesh_regions(uv: np.ndarray) -> list[str]:
    return [region_of(u, v) for u, v in uv]


def draw_frame(img: np.ndarray, fr: FrameData, st: FrameStats | None = None,
               near_thr: float = 0.15, labels: bool = True) -> np.ndarray:
    """Draw face regions, head outline and hands onto img (BGR, same size as frame)."""
    if fr.face is not None:
        ff = face_frame(fr.face, fr.width, fr.height)
        if ff is not None:
            uv = ff.to_local(ff.mesh_px)
            regs = _mesh_regions(uv)
            dim = 0.45 if fr.face_stale else 1.0
            for (x, y), r in zip(ff.mesh_px, regs):
                c = tuple(int(v * dim) for v in REGION_COLORS[r])
                cv2.circle(img, (int(x), int(y)), 1, c, -1, cv2.LINE_AA)
            cv2.polylines(img, [ff.hull.astype(np.int32)], True, (90, 90, 90), 1, cv2.LINE_AA)
            if labels:
                anchors = {"forehead": (0, -0.56), "eyebrows": (0, -0.33), "left_cheek": (0.3, -0.05),
                           "right_cheek": (-0.3, -0.05), "nose": (0, -0.08), "mouth": (0, 0.22),
                           "chin": (0, 0.5), "jaw": (0.45, 0.35), "hairline_scalp": (0, -0.95)}
                scale = max(0.3, min(0.5, ff.face_width / 400))
                for r, (u, v) in anchors.items():
                    x, y = ff.to_image(np.array([[u, v]]))[0]
                    hl = st is not None and st.region == r and st.near
                    _text(img, r.replace("_", " "), (int(x) - 20, int(y)), scale,
                          (255, 255, 255) if hl else REGION_COLORS[r], 2 if hl else 1)
            if fr.face_stale:
                _text(img, "face held (occluded)", (10, fr.height - 12), 0.5, (0, 200, 255))
    if fr.pose is not None:  # body pose fallback: arms and rough hand points
        pp = to_pixels(fr.pose, fr.width, fr.height)
        col = (80, 220, 120) if (st is not None and st.pose_hair) else (150, 150, 150)
        for a, b in ((11, 13), (13, 15), (12, 14), (14, 16)):  # shoulder-elbow-wrist
            if np.all(np.isfinite(pp[[a, b]])):
                cv2.line(img, tuple(pp[a].astype(int)), tuple(pp[b].astype(int)), col, 1, cv2.LINE_AA)
        for i in range(15, 23):
            if np.all(np.isfinite(pp[i])):
                cv2.circle(img, tuple(pp[i].astype(int)), 4, col, 1, cv2.LINE_AA)
    for h in fr.hands:
        px = to_pixels(h.landmarks, fr.width, fr.height).astype(int)
        for a, b in HAND_EDGES:
            cv2.line(img, tuple(px[a]), tuple(px[b]), (240, 240, 240), 2, cv2.LINE_AA)
        for i, (x, y) in enumerate(px):
            tip = i in FINGERTIPS
            cv2.circle(img, (int(x), int(y)), 5 if tip else 3, (255, 200, 80) if tip else (200, 120, 40), -1, cv2.LINE_AA)
    if st is not None and st.tip_uv is not None and st.valid and fr.face is not None:
        ff = face_frame(fr.face, fr.width, fr.height)
        if ff is not None:
            x, y = ff.to_image(np.array([st.tip_uv]))[0]
            col = (80, 80, 255) if st.near else (0, 220, 255)
            cv2.circle(img, (int(x), int(y)), 11, col, 2, cv2.LINE_AA)
    return img


def _text(img, s, org, scale=0.5, color=(255, 255, 255), thick=1):
    # Dark outline from offset copies at the same thickness: a thicker stroke
    # also widens OpenCV's letter spacing, which left ghost letters.
    x, y = org
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (1, 1)):
        cv2.putText(img, s, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_status(img: np.ndarray, st: FrameStats, fps: float | None = None) -> None:
    lines = []
    if not st.valid:
        lines.append("No face found - face the camera")
    else:
        d = f"{st.min_dist:.2f}" if st.tip_uv is not None else "-"
        lines.append(f"nearest region: {st.region or '-'}   fingertip dist: {d} fw")
        if st.tip_uv is not None:
            lines.append(f"pinch {st.pinch:.2f}  openness {st.openness:.2f}  hands near {st.hands_near}")
        if st.lip_contact or st.hair_contact:
            hair = "hair (body pose)" if st.pose_hair else "hair"
            lines.append("contact: " + " + ".join(n for n, on in (("lips", st.lip_contact),
                                                                  (hair, st.hair_contact)) if on))
    if fps is not None:
        lines.append(f"{fps:.1f} fps")
    for i, s in enumerate(lines):
        _text(img, s, (10, 22 + 20 * i), 0.5, (255, 255, 255))


__all__ = ["draw_frame", "draw_status", "REGION_COLORS", "REGIONS"]
