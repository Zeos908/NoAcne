"""Synthetic landmark clips for bootstrapping, tests and offline demos.

This makes FrameData sequences that look like MediaPipe output: a face mesh
(from an anonymous template in assets/face_template.npy) and a simple
kinematic 21-point hand model acting out each label. Every "participant" gets
its own face size, position, head tilt, hand size, noise level, dominant hand
and habits, so grouped cross-validation is meaningful *within* synthetic data.

IMPORTANT: synthetic data is a stand-in so the pipeline, tests and demo work
before real data exists. It does not prove real-world accuracy. Collect real
clips with `python -m noacne.collect` and retrain (see README).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import ASSETS_DIR
from .frames import FrameData, Hand

LABELS = ("picking", "nail_biting", "hair", "resting_chin", "scratch", "glasses",
          "drinking", "eating", "other_near_face", "none")

_FACE_UV: np.ndarray | None = None


def face_template() -> np.ndarray:
    global _FACE_UV
    if _FACE_UV is None:
        _FACE_UV = np.load(ASSETS_DIR / "face_template.npy").astype(np.float64)
    return _FACE_UV


# ------------------------------------------------------------------ hand model
# Right hand, palm toward the camera, fingers pointing up (-y). Unit = hand
# size (wrist -> middle MCP), the same normalization the features use.
_MCP = {  # finger -> (base point, base direction angle in degrees, segment lengths)
    "index": ((-0.28, -0.95), -100.0, (0.42, 0.25, 0.22)),
    "middle": ((0.00, -1.00), -90.0, (0.47, 0.28, 0.24)),
    "ring": ((0.22, -0.95), -80.0, (0.44, 0.27, 0.23)),
    "pinky": ((0.40, -0.85), -70.0, (0.33, 0.20, 0.20)),
}
_FINGER_IDX = {"index": (5, 6, 7, 8), "middle": (9, 10, 11, 12),
               "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}


def hand_pose(curl: dict[str, float], thumb: str = "out", pinch_gap: float = 0.1,
              spread: float = 1.0) -> np.ndarray:
    """21x3 hand points in hand units. curl 0 = straight, 1 = fist.
    thumb: "out" (extended), "tuck" (across the palm) or "pinch" (meets index tip)."""
    p = np.zeros((21, 3))
    for name, (base, ang, segs) in _MCP.items():
        c = float(np.clip(curl.get(name, 0.0), 0, 1))
        idx = _FINGER_IDX[name]
        a = np.deg2rad(-90 + (ang + 90) * spread)
        d = np.array([np.cos(a), np.sin(a)])
        pos = np.array([base[0], base[1], 0.0])
        p[idx[0]] = pos
        alpha = 0.0
        for k, seg in enumerate(segs):
            alpha += c * np.pi / 2  # each joint flexes up to 90 degrees
            step = np.r_[d * np.cos(alpha) * seg, -np.sin(alpha) * seg]
            pos = pos + step
            p[idx[k + 1]] = pos
    p[1] = (-0.25, -0.20, 0)
    p[2] = (-0.45, -0.42, -0.05)
    if thumb == "pinch":
        tgt = p[8] + np.array([-pinch_gap, 0.02, 0.0])
        for k, f in ((3, 0.55), (4, 1.0)):
            mid = p[2] + (tgt - p[2]) * f
            if k == 3:
                mid = mid + np.array([-0.08, 0.02, 0])
            p[k] = mid
    elif thumb == "tuck":
        p[3] = (-0.30, -0.62, -0.10)
        p[4] = (-0.08, -0.70, -0.12)
    else:
        p[3] = (-0.60, -0.60, -0.08)
        p[4] = (-0.72, -0.78, -0.10)
    return p


def place_hand(pose: np.ndarray, anchor_idx: int | np.ndarray, target_px: np.ndarray,
               angle: float, size_px: float, left: bool) -> np.ndarray:
    """Rotate/scale a pose so its anchor lands on target_px. angle: direction the
    fingers point, radians in image coordinates (-pi/2 = up)."""
    q = pose.copy()
    if left:
        q[:, 0] = -q[:, 0]
    rot = angle + np.pi / 2  # pose points up (-y) by default
    c, s = np.cos(rot), np.sin(rot)
    xy = q[:, :2] @ np.array([[c, s], [-s, c]]) * size_px
    anchor = xy[anchor_idx] if np.ndim(anchor_idx) == 0 else xy[list(anchor_idx)].mean(0)
    xy = xy - anchor + target_px
    return np.c_[xy, q[:, 2] * size_px]


# ----------------------------------------------------------------- participant

@dataclass
class Participant:
    pid: str
    width: int
    height: int
    fw: float  # face width in pixels
    center: tuple[float, float]  # nose tip position, pixels
    roll: float  # head tilt, radians
    hand_scale: float  # hand size / face width
    noise: float  # landmark noise, face widths
    dominant_left: bool
    fps: float
    pinch_pref: float
    face_drop: float  # chance face detection fails while a hand covers it

    @classmethod
    def random(cls, pid: str, rng: np.random.Generator) -> "Participant":
        w, h = 640, 480
        fw = rng.uniform(110, 210)
        return cls(
            pid, w, h, fw,
            (w / 2 + rng.uniform(-90, 90), h / 2 + rng.uniform(-50, 40)),
            np.deg2rad(rng.uniform(-10, 10)), rng.uniform(0.55, 0.75),
            rng.uniform(0.002, 0.007), bool(rng.random() < 0.15),
            rng.uniform(12, 15.5), rng.uniform(0.3, 0.9), rng.uniform(0.1, 0.5))


class Scene:
    """Frame generator for one clip."""

    def __init__(self, p: Participant, rng: np.random.Generator, duration: float):
        self.p, self.rng, self.duration = p, rng, duration
        n = int(duration * p.fps)
        dt = rng.normal(1.0 / p.fps, 0.004, n).clip(0.03, 0.12)
        self.ts = np.concatenate([[0.0], np.cumsum(dt)[:-1]])
        self.sway = rng.uniform(0.005, 0.03), rng.uniform(0.1, 0.4), rng.uniform(0, 6.28)
        self.lean = rng.uniform(0.92, 1.08)  # leaning in/out of this clip

    def face_at(self, t: float) -> tuple[np.ndarray, float, np.ndarray, float]:
        p = self.p
        amp, fr, ph = self.sway
        fw = p.fw * self.lean * (1 + 0.02 * np.sin(2 * np.pi * fr * 0.5 * t))
        cx = p.center[0] + amp * fw * np.sin(2 * np.pi * fr * t + ph)
        cy = p.center[1] + 0.5 * amp * fw * np.cos(2 * np.pi * fr * t + ph)
        roll = p.roll + 0.03 * np.sin(2 * np.pi * fr * 0.7 * t)
        c, s = np.cos(roll), np.sin(roll)
        rot = np.array([[c, -s], [s, c]])
        uv = face_template()
        xy = uv[:, :2] @ rot.T * fw + np.array([cx, cy])
        return xy, fw, rot, roll

    def uv_to_px(self, uv, t: float) -> np.ndarray:
        _, fw, rot, _ = self.face_at(t)
        amp, fr, ph = self.sway
        cx = self.p.center[0] + amp * fw * np.sin(2 * np.pi * fr * t + ph)
        cy = self.p.center[1] + 0.5 * amp * fw * np.cos(2 * np.pi * fr * t + ph)
        return np.asarray(uv) @ rot.T * fw + np.array([cx, cy])

    def frame(self, t: float, hands: list[tuple[np.ndarray, bool]], covering: bool) -> FrameData:
        p, rng = self.p, self.rng
        xy, fw, _, _ = self.face_at(t)
        fr = FrameData(ts=float(t), width=p.width, height=p.height)
        drop = covering and rng.random() < p.face_drop
        if not drop and rng.random() > 0.01:
            xy = xy + rng.normal(0, p.noise * fw, xy.shape) + rng.normal(0, p.noise * fw * 0.5, 2)
            z = face_template()[:, 2] * fw / p.width
            fr.face = np.c_[xy[:, 0] / p.width, xy[:, 1] / p.height, z].astype(np.float32)
        for pts, left in hands:
            if rng.random() < 0.02:
                continue  # hand detection hiccup
            pts = pts.copy()
            pts[:, :2] += rng.normal(0, p.noise * 1.4 * fw, (21, 2))
            if not (np.all(pts[:, 0] > -20) and np.all(pts[:, 0] < p.width + 20)
                    and np.all(pts[:, 1] < p.height + 20)):
                continue  # out of frame
            lm = np.c_[pts[:, 0] / p.width, pts[:, 1] / p.height, pts[:, 2] / p.width]
            fr.hands.append(Hand(lm.astype(np.float32), "Left" if left else "Right"))
        return fr


def _smooth_step(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _side_angle(u: float, rng) -> float:
    """Finger direction for a hand reaching a face point at horizontal offset u:
    from below, tilted toward the face midline."""
    tilt = np.deg2rad(rng.uniform(10, 40))
    return -np.pi / 2 + (-tilt if u > 0 else tilt) * (1 if abs(u) > 0.05 else 0.3)


def _rest_px(scene: Scene, left: bool) -> np.ndarray:
    """Where a hand sits when not near the face (desk/keyboard), pixels."""
    p = scene.p
    x = p.center[0] + (-1 if left else 1) * p.fw * scene.rng.uniform(0.3, 1.0)
    return np.array([x, p.center[1] + p.fw * scene.rng.uniform(1.6, 2.4)])


# --------------------------------------------------------------------- clips

def make_clip(label: str, p: Participant, rng: np.random.Generator,
              duration: float = 10.0, **opts) -> list[FrameData]:
    sc = Scene(p, rng, duration)
    left = p.dominant_left if rng.random() < 0.75 else not p.dominant_left
    size = p.fw * p.hand_scale
    hs = size * rng.uniform(0.95, 1.05)
    frames = []
    gen = _GENERATORS[label]
    state = gen(sc, rng, left, **opts)
    for t in sc.ts:
        hands, covering = state(t, hs)
        frames.append(sc.frame(t, hands, covering))
    return frames


def _contact_plan(rng, duration, lead=(0.3, 1.5)):
    """Hand travels to the face, stays, and (sometimes) leaves before the end."""
    t0 = rng.uniform(*lead)
    t1 = duration + 1 if rng.random() < 0.7 else duration - rng.uniform(0.5, 1.5)
    return t0, t1


def _travel(sc, t, t0, t1, rest, target, travel=0.6):
    """Blend between the rest position and the face target (pixels)."""
    a = _smooth_step((t - (t0 - travel)) / travel) * (1 - _smooth_step((t - t1) / travel))
    return rest + (target - rest) * a, a


def gen_picking(sc: Scene, rng, left, region: int | None = None):
    regions = [((0.25, 0.42), (-0.15, 0.10)), ((-0.42, -0.25), (-0.15, 0.10)),  # cheeks
               ((-0.2, 0.2), (-0.62, -0.45)),  # forehead
               ((-0.18, 0.18), (0.42, 0.58)),  # chin
               ((-0.08, 0.08), (-0.15, 0.0)),  # nose
               ((0.28, 0.42), (0.15, 0.4)), ((-0.42, -0.28), (0.15, 0.4))]  # jaw
    (ulo, uhi), (vlo, vhi) = regions[rng.integers(len(regions)) if region is None else region]
    spot = np.array([rng.uniform(ulo, uhi), rng.uniform(vlo, vhi)])
    use_pinch = rng.random() < sc.p.pinch_pref
    freq, amp = rng.uniform(2.5, 6.5), rng.uniform(0.004, 0.02)
    wander_f, wander = rng.uniform(0.1, 0.5), rng.uniform(0.005, 0.03)
    gap_f, gap_ph = rng.uniform(0.8, 3.0), rng.uniform(0, 6.28)
    others = rng.uniform(0.4, 0.9)
    angle = _side_angle(spot[0], rng)
    t0, t1 = _contact_plan(rng, sc.duration)
    rest = _rest_px(sc, left)
    pauses = rng.uniform(0, sc.duration, 2)  # brief stillness while picking

    def state(t, hs):
        moving = 0.3 if np.any(np.abs(t - pauses) < 0.4) else 1.0
        off = (amp * moving * np.array([np.sin(2 * np.pi * freq * t), np.cos(2 * np.pi * freq * 1.3 * t)])
               + wander * np.array([np.sin(2 * np.pi * wander_f * t), np.cos(2 * np.pi * wander_f * t)]))
        target = sc.uv_to_px(spot + off, t)
        if use_pinch:
            gap = 0.04 + 0.12 * (0.5 + 0.5 * np.sin(2 * np.pi * gap_f * t + gap_ph)) * moving
            pose = hand_pose({"index": 0.35, "middle": others, "ring": others, "pinky": others},
                             thumb="pinch", pinch_gap=gap)
            anchor = np.array([4, 8])
        else:
            pose = hand_pose({"index": 0.1, "middle": others, "ring": others, "pinky": others},
                             thumb="tuck")
            anchor = 8
        tgt, a = _travel(sc, t, t0, t1, rest, target)
        return [(place_hand(pose, anchor, tgt, angle, hs, left), left)], a > 0.9
    return state


def gen_nail_biting(sc: Scene, rng, left):
    spot = np.array([rng.uniform(-0.08, 0.08), rng.uniform(0.17, 0.26)])
    fingers = [("index", 8), ("middle", 12), ("thumb", 4), ("ring", 16)]
    switch_every = rng.uniform(2.0, 4.0)
    freq, amp = rng.uniform(1.5, 5.0), rng.uniform(0.003, 0.012)
    curl = rng.uniform(0.25, 0.6)
    t0, t1 = _contact_plan(rng, sc.duration)
    rest = _rest_px(sc, left)
    angle = -np.pi / 2 + rng.uniform(-0.5, 0.5)
    order = rng.permutation(len(fingers))

    def state(t, hs):
        name, tip = fingers[order[int(t / switch_every) % len(fingers)]]
        cur = {"index": curl, "middle": curl, "ring": curl, "pinky": curl}
        if name != "thumb":
            cur[name] = 0.15
        pose = hand_pose(cur, thumb="out" if name == "thumb" else "tuck")
        off = amp * np.array([np.sin(2 * np.pi * freq * t), np.sin(2 * np.pi * freq * 0.7 * t)])
        target = sc.uv_to_px(spot + off, t)
        tgt, a = _travel(sc, t, t0, t1, rest, target)
        return [(place_hand(pose, tip, tgt, angle, hs, left), left)], a > 0.9
    return state


def gen_hair(sc: Scene, rng, left):
    side = 1 if not left else -1
    if rng.random() < 0.6:  # top / hairline
        spot = np.array([side * rng.uniform(0.0, 0.45), rng.uniform(-1.05, -0.74)])
    else:  # side of the head
        spot = np.array([side * rng.uniform(0.53, 0.62), rng.uniform(-0.6, -0.2)])
    twirl = rng.random() < 0.6
    freq = rng.uniform(1.0, 3.0) if twirl else rng.uniform(0.3, 0.8)
    radius = rng.uniform(0.02, 0.06)
    angle = -np.pi / 2 + side * rng.uniform(0.2, 0.9)
    t0, t1 = _contact_plan(rng, sc.duration)
    rest = _rest_px(sc, left)

    def state(t, hs):
        if twirl:
            off = radius * np.array([np.cos(2 * np.pi * freq * t), np.sin(2 * np.pi * freq * t)])
        else:  # pull: slide out along the hair, then return
            ph = (t * freq) % 1.0
            off = np.array([side * 0.6, 0.3]) * radius * 2 * np.sin(np.pi * ph)
        pose = hand_pose({"index": 0.35, "middle": 0.6, "ring": 0.7, "pinky": 0.7},
                         thumb="pinch", pinch_gap=0.05 + 0.05 * np.sin(2 * np.pi * freq * t))
        target = sc.uv_to_px(spot + off, t)
        tgt, a = _travel(sc, t, t0, t1, rest, target)
        return [(place_hand(pose, np.array([4, 8]), tgt, angle, hs, left), left)], False
    return state


def gen_resting_chin(sc: Scene, rng, left):
    style = rng.choice(["fist", "cup", "knuckles", "palm_cheek"])
    side = -1 if left else 1  # hand on its own side
    drift_f, drift = rng.uniform(0.05, 0.3), rng.uniform(0.003, 0.02)
    t0 = rng.uniform(0.2, 1.2)
    rest = _rest_px(sc, left)
    if style == "fist":
        pose = hand_pose({k: rng.uniform(0.85, 1.0) for k in _MCP},
                         thumb=rng.choice(["out", "tuck"]))
        anchor, spot, angle = 6, np.array([rng.uniform(-0.1, 0.1), rng.uniform(0.62, 0.72)]), -np.pi / 2
    elif style == "knuckles":  # fingers curled, knuckles under chin/jaw
        pose = hand_pose({k: rng.uniform(0.6, 0.85) for k in _MCP}, thumb="tuck")
        anchor, spot = 10, np.array([side * rng.uniform(0.1, 0.3), rng.uniform(0.55, 0.68)])
        angle = -np.pi / 2 + side * rng.uniform(0.2, 0.6)
    elif style == "cup":  # palm under jaw, fingers along the cheek
        pose = hand_pose({k: rng.uniform(0.0, 0.3) for k in _MCP}, thumb="out")
        anchor, spot = 12, np.array([side * rng.uniform(0.3, 0.45), rng.uniform(-0.25, 0.0)])
        angle = -np.pi / 2 - side * rng.uniform(0.0, 0.3)
    else:  # palm against the cheek, fingers up toward the temple
        pose = hand_pose({k: rng.uniform(0.0, 0.25) for k in _MCP}, thumb="out")
        anchor, spot = 9, np.array([side * rng.uniform(0.3, 0.45), rng.uniform(0.05, 0.25)])
        angle = -np.pi / 2 - side * rng.uniform(0.1, 0.4)

    def state(t, hs):
        off = drift * np.array([np.sin(2 * np.pi * drift_f * t), np.cos(2 * np.pi * drift_f * 0.8 * t)])
        target = sc.uv_to_px(spot + off, t)
        tgt, a = _travel(sc, t, t0, sc.duration + 1, rest, target)
        return [(place_hand(pose, anchor, tgt, angle, hs, left), left)], a > 0.9
    return state


def gen_scratch(sc: Scene, rng, left):
    spot = np.array([rng.uniform(-0.4, 0.4), rng.uniform(-0.6, 0.5)])
    n = rng.integers(1, 3)
    starts = np.sort(rng.uniform(0.5, sc.duration - 3, n))
    lens = rng.uniform(0.8, 2.2, n)
    freq, amp = rng.uniform(3.5, 7.0), rng.uniform(0.03, 0.07)
    angle = _side_angle(spot[0], rng)
    rest = _rest_px(sc, left)
    pose = hand_pose({"index": 0.2, "middle": 0.25, "ring": 0.7, "pinky": 0.8}, thumb="tuck")

    def state(t, hs):
        k = np.searchsorted(starts, t) - 1
        t0 = starts[max(k, 0)]
        t1 = t0 + lens[max(k, 0)]
        off = np.array([amp * np.sin(2 * np.pi * freq * t), 0.3 * amp * np.cos(2 * np.pi * freq * t)])
        target = sc.uv_to_px(spot + off, t)
        tgt, a = _travel(sc, t, t0, t1, rest, target, travel=0.35)
        return [(place_hand(pose, 8, tgt, angle, hs, left), left)], False
    return state


def gen_glasses(sc: Scene, rng, left):
    if rng.random() < 0.6:
        spot = np.array([rng.uniform(-0.04, 0.04), rng.uniform(-0.34, -0.26)])
    else:
        spot = np.array([(-1 if left else 1) * rng.uniform(0.42, 0.5), rng.uniform(-0.38, -0.2)])
    n = rng.integers(1, 3)
    starts = np.sort(rng.uniform(0.5, sc.duration - 2, n))
    lens = rng.uniform(0.3, 1.1, n)
    angle = _side_angle(spot[0], rng)
    rest = _rest_px(sc, left)
    pose = hand_pose({"index": 0.1, "middle": 0.7, "ring": 0.8, "pinky": 0.8}, thumb="tuck")

    def state(t, hs):
        k = max(np.searchsorted(starts, t) - 1, 0)
        target = sc.uv_to_px(spot + np.array([0, -0.03 * np.clip(t - starts[k], 0, 0.5)]), t)
        tgt, a = _travel(sc, t, starts[k], starts[k] + lens[k], rest, target, travel=0.35)
        return [(place_hand(pose, 8, tgt, angle, hs, left), left)], False
    return state


def gen_drinking(sc: Scene, rng, left):
    n = rng.integers(1, 3)
    starts = np.sort(rng.uniform(0.5, sc.duration - 3.5, n))
    lens = rng.uniform(1.0, 2.6, n)
    side = -1 if left else 1
    # Hand wrapped around a mug held at the mouth: fingers curled, pointing
    # across the lower face toward the midline.
    spot = np.array([side * rng.uniform(0.0, 0.12), rng.uniform(0.22, 0.42)])
    pose = hand_pose({k: rng.uniform(0.6, 0.85) for k in _MCP}, thumb="out", spread=0.6)
    angle = (np.pi if side > 0 else 0.0) + rng.uniform(-0.4, 0.4)
    rest = _rest_px(sc, left)

    def state(t, hs):
        k = max(np.searchsorted(starts, t) - 1, 0)
        target = sc.uv_to_px(spot, t)
        tgt, a = _travel(sc, t, starts[k], starts[k] + lens[k], rest, target, travel=0.5)
        return [(place_hand(pose, 10, tgt, angle, hs, left), left)], a > 0.9
    return state


def gen_eating(sc: Scene, rng, left):
    period = rng.uniform(2.0, 4.0)
    dwell = rng.uniform(0.4, 1.0)
    spot = np.array([rng.uniform(-0.05, 0.05), rng.uniform(0.18, 0.26)])
    pose = hand_pose({"index": 0.3, "middle": 0.5, "ring": 0.7, "pinky": 0.7},
                     thumb="pinch", pinch_gap=0.03)
    angle = -np.pi / 2 + rng.uniform(-0.4, 0.4)
    rest = _rest_px(sc, left)
    phase = rng.uniform(0, period)

    def state(t, hs):
        t0 = np.floor((t + phase) / period) * period - phase + 0.5
        target = sc.uv_to_px(spot, t)
        tgt, a = _travel(sc, t, t0, t0 + dwell, rest, target, travel=0.35)
        return [(place_hand(pose, np.array([4, 8]), tgt, angle, hs, left), left)], False
    return state


def gen_other(sc: Scene, rng, left):
    kind = rng.choice(["phone", "forehead", "rub_eyes", "gesture", "chin_stroke"])
    side = -1 if left else 1
    rest = _rest_px(sc, left)
    if kind == "phone":
        pose = hand_pose({k: 0.15 for k in _MCP}, thumb="out")
        spot = np.array([side * rng.uniform(0.55, 0.65), rng.uniform(-0.1, 0.15)])
        anchor, angle, t0, t1 = 9, -np.pi / 2 + side * 0.2, rng.uniform(0.3, 1), sc.duration + 1
    elif kind == "forehead":
        pose = hand_pose({k: 0.1 for k in _MCP}, thumb="out")
        spot = np.array([rng.uniform(-0.1, 0.1), rng.uniform(-0.55, -0.4)])
        anchor, angle = 9, -np.pi + rng.uniform(-0.3, 0.3) if side > 0 else rng.uniform(-0.3, 0.3)
        t0, t1 = rng.uniform(0.3, 2), rng.uniform(5, sc.duration + 1)
    elif kind == "rub_eyes":
        pose = hand_pose({"index": 0.2, "middle": 0.2, "ring": 0.6, "pinky": 0.7}, thumb="tuck")
        spot = np.array([side * rng.uniform(0.2, 0.32), rng.uniform(-0.32, -0.25)])
        anchor, angle = 8, _side_angle(spot[0], rng)
        t0 = rng.uniform(1, 5)
        t1 = t0 + rng.uniform(1.0, 2.5)
    elif kind == "gesture":  # hand passing in front of the face while talking
        pose = hand_pose({k: rng.uniform(0, 0.4) for k in _MCP}, thumb="out")
        spot = np.array([0.0, 0.3])
        anchor, angle, t0, t1 = 9, -np.pi / 2, rng.uniform(1, 4), 0.0
        t1 = t0 + rng.uniform(1, 3)
    else:  # stroking the chin while thinking
        pose = hand_pose({"index": 0.5, "middle": 0.7, "ring": 0.8, "pinky": 0.8}, thumb="out")
        spot = np.array([rng.uniform(-0.1, 0.1), rng.uniform(0.55, 0.65)])
        anchor, angle = 4, -np.pi / 2 + side * 0.6
        t0, t1 = rng.uniform(0.5, 2), rng.uniform(4, 7)
    sweep = kind in ("gesture", "chin_stroke", "rub_eyes")
    amp = {"gesture": 0.5, "chin_stroke": 0.05, "rub_eyes": 0.04}.get(kind, 0.005)
    freq = {"gesture": 0.6, "chin_stroke": 1.2, "rub_eyes": 3.0}.get(kind, 0.2)

    def state(t, hs):
        off = np.array([amp * np.sin(2 * np.pi * freq * t), 0.2 * amp * np.cos(2 * np.pi * freq * t)])
        if not sweep:
            off *= 0.5
        target = sc.uv_to_px(spot + off, t)
        tgt, a = _travel(sc, t, t0, t1, rest, target, travel=0.5)
        return [(place_hand(pose, anchor, tgt, angle, hs, left), left)], kind == "forehead" and a > 0.9
    return state


def gen_none(sc: Scene, rng, left):
    kind = rng.choice(["typing", "absent", "wave"])
    rest_l, rest_r = _rest_px(sc, True), _rest_px(sc, False)
    pose = hand_pose({k: 0.3 for k in _MCP}, thumb="out")

    def state(t, hs):
        if kind == "absent":
            return [], False
        out = []
        for rest, lft in ((rest_l, True), (rest_r, False)):
            off = np.array([np.sin(9 * t + lft) * 4, np.cos(7 * t) * 3])
            if kind == "wave" and not lft:
                off = np.array([np.sin(2 * t) * 60, -sc.p.fw * 0.8 * (0.5 + 0.5 * np.sin(t))])
            out.append((place_hand(pose, 9, rest + off, -np.pi / 2, hs, lft), lft))
        return out, False
    return state


_GENERATORS = {
    "picking": gen_picking, "nail_biting": gen_nail_biting, "hair": gen_hair,
    "resting_chin": gen_resting_chin, "scratch": gen_scratch, "glasses": gen_glasses,
    "drinking": gen_drinking, "eating": gen_eating, "other_near_face": gen_other,
    "none": gen_none,
}


def make_dataset(n_participants: int = 8, clips_per_label: int = 12, seed: int = 0,
                 duration: float = 10.0):
    """Yield (participant_id, label, frames) for a synthetic dataset."""
    root = np.random.default_rng(seed)
    for i in range(n_participants):
        prng = np.random.default_rng(root.integers(1 << 32))
        p = Participant.random(f"synth{i:02d}", prng)
        for label in LABELS:
            for _ in range(clips_per_label):
                yield p.pid, label, make_clip(label, p, prng, duration)


def demo_sequence(seed: int = 1) -> list[tuple[str, list[FrameData]]]:
    """The rehearsed demo: chin resting (should stay quiet), then cheek picking."""
    rng = np.random.default_rng(seed)
    p = Participant.random("demo", rng)
    p.face_drop = 0.2
    rest = make_clip("resting_chin", p, np.random.default_rng(seed + 1), 30.0)
    cheek = 1 if p.dominant_left else 0  # the cheek on the picking hand's side
    pick = make_clip("picking", p, np.random.default_rng(seed + 2), 12.0, region=cheek)
    return [("resting_chin", rest), ("picking", pick)]
