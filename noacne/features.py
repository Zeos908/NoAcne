"""Sliding-window features over per-frame hand/face measurements.

The same `WindowFeaturizer` runs live, in replay, and when building training
data, so the classifier always sees features computed exactly the same way.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .geometry import DIST_CAP, REGIONS, FrameStats, is_glasses_zone

FEATURE_NAMES: list[str] = [
    "near_frac", "min_dist", "mean_dist", "std_dist", "dwell_s",
    "pinch_mean", "pinch_std", "pinch_min", "openness_mean",
    "jitter", "jitter_hf",
    *[f"region_{r}" for r in REGIONS],
    "region_repeat", "spot_spread", "hands_near", "mouth_frac", "hairline_frac",
    "tips_near_mean", "hand_scale_mean", "wrist_v_mean", "tip_v_mean", "tip_u_abs_mean",
    "glasses_frac", "face_seen_frac",
]

# Bump when per-frame measurements change meaning, so cached training windows
# from an older version are rebuilt instead of mixed with new ones.
# 2: curled fingertips behind their own knuckles no longer count as touching.
FEATURES_VERSION = 2

# Rule inputs, not classifier inputs: they ride along in Window.features but are
# not part of FEATURE_NAMES, so trained models keep working unchanged.
RULE_FEATURES: list[str] = ["lip_frac", "lip_tip_frac", "lip_dwell_s", "hair_frac", "hair_dwell_s"]

HF_RATE = 15.0  # Hz, resampling rate for the high-frequency motion feature
HF_BAND = (2.0, 7.5)  # Hz; 8 Hz is above Nyquist at 15 fps


@dataclass
class Window:
    ts: float  # time of the window's last frame
    features: dict[str, float]
    main_region: str | None
    n_frames: int

    @property
    def vector(self) -> np.ndarray:
        return np.array([self.features[n] for n in FEATURE_NAMES], dtype=np.float64)


def _hf_amplitude(ts: np.ndarray, xy: np.ndarray) -> float:
    """RMS amplitude (face widths) of fingertip motion in the HF_BAND."""
    if len(ts) < 6 or ts[-1] - ts[0] < 0.6:
        return 0.0
    grid = np.arange(ts[0], ts[-1], 1.0 / HF_RATE)
    if len(grid) < 8:
        return 0.0
    total = 0.0
    freqs = np.fft.rfftfreq(len(grid), 1.0 / HF_RATE)
    band = (freqs >= HF_BAND[0]) & (freqs <= HF_BAND[1])
    for k in range(2):
        sig = np.interp(grid, ts, xy[:, k])
        sig = sig - np.polyval(np.polyfit(grid - grid[0], sig, 1), grid - grid[0])
        spec = np.abs(np.fft.rfft(sig * np.hanning(len(sig)))) ** 2
        total += spec[band].sum() / max(spec.sum(), 1e-12) * np.mean(sig ** 2)
    return float(np.sqrt(total))


def compute_window(frames: list[FrameStats], dwell_s: float,
                   lip_dwell_s: float = 0.0, hair_dwell_s: float = 0.0) -> Window:
    n = len(frames)
    f: dict[str, float] = {}
    near = [s for s in frames if s.near]
    dists = np.array([s.min_dist for s in frames]) if n else np.array([DIST_CAP])
    f["near_frac"] = len(near) / n if n else 0.0
    f["min_dist"] = float(dists.min())
    f["mean_dist"] = float(dists.mean())
    f["std_dist"] = float(dists.std())
    f["dwell_s"] = dwell_s

    pinch = np.array([s.pinch for s in near if np.isfinite(s.pinch)])
    f["pinch_mean"] = float(pinch.mean()) if len(pinch) else 1.0
    f["pinch_std"] = float(pinch.std()) if len(pinch) else 0.0
    f["pinch_min"] = float(pinch.min()) if len(pinch) else 1.0
    opn = [s.openness for s in near if np.isfinite(s.openness)]
    f["openness_mean"] = float(np.mean(opn)) if opn else 1.5

    # Fingertip motion while near the face (face-local units, per second).
    speeds = []
    for a, b in zip(frames, frames[1:]):
        if a.near and b.near and a.tip_uv and b.tip_uv:
            dt = b.ts - a.ts
            if 0 < dt < 0.5:
                speeds.append(np.hypot(b.tip_uv[0] - a.tip_uv[0], b.tip_uv[1] - a.tip_uv[1]) / dt)
    f["jitter"] = float(np.mean(speeds)) if speeds else 0.0
    if len(near) >= 6:
        ts = np.array([s.ts for s in near])
        xy = np.array([s.tip_uv for s in near])
        f["jitter_hf"] = _hf_amplitude(ts, xy)
    else:
        f["jitter_hf"] = 0.0

    regions = [s.region for s in near]
    for r in REGIONS:
        f[f"region_{r}"] = regions.count(r) / len(near) if near else 0.0
    f["region_repeat"] = max((f[f"region_{r}"] for r in REGIONS), default=0.0)
    if len(near) >= 2:
        xy = np.array([s.tip_uv for s in near])
        f["spot_spread"] = float(np.sqrt(xy[:, 0].var() + xy[:, 1].var()))
    else:
        f["spot_spread"] = 0.0
    f["hands_near"] = float(max((s.hands_near for s in frames), default=0))
    f["mouth_frac"] = sum(1 for s in near if s.region == "mouth") / n if n else 0.0
    f["hairline_frac"] = sum(1 for s in near if s.region == "hairline_scalp") / n if n else 0.0
    f["tips_near_mean"] = float(np.mean([s.tips_near for s in near])) if near else 0.0
    hs = [s.hand_scale for s in near if np.isfinite(s.hand_scale)]
    f["hand_scale_mean"] = float(np.mean(hs)) if hs else 0.0
    f["wrist_v_mean"] = float(np.mean([s.wrist_uv[1] for s in near if s.wrist_uv])) if near else 2.0
    f["tip_v_mean"] = float(np.mean([s.tip_uv[1] for s in near])) if near else 0.0
    f["tip_u_abs_mean"] = float(np.mean([abs(s.tip_uv[0]) for s in near])) if near else 0.0
    f["glasses_frac"] = (
        sum(1 for s in near if is_glasses_zone(*s.tip_uv)) / len(near) if near else 0.0
    )
    f["face_seen_frac"] = sum(1 for s in frames if s.valid and not s.face_stale) / n if n else 0.0
    f["lip_frac"] = sum(1 for s in frames if s.lip_contact) / n if n else 0.0
    f["lip_tip_frac"] = sum(1 for s in frames if s.lip_tip_contact) / n if n else 0.0
    f["lip_dwell_s"] = lip_dwell_s
    f["hair_frac"] = sum(1 for s in frames if s.hair_contact) / n if n else 0.0
    f["hair_dwell_s"] = hair_dwell_s

    main = max(set(regions), key=regions.count) if regions else None
    if main is None and f["hair_frac"] > 0.5:  # hand in the hair, fingertips not "near"
        main = "hairline_scalp"
    return Window(frames[-1].ts if frames else 0.0, f, main, n)


class Dwell:
    """How long a condition has held, ignoring dropouts up to `gap_s`."""

    def __init__(self, gap_s: float = 0.5):
        self.gap_s = gap_s
        self.since: float | None = None
        self.last: float | None = None

    def reset(self) -> None:
        self.since = self.last = None

    def update(self, now: float, on: bool) -> None:
        if on:
            if self.since is None or self.last is None or now - self.last > self.gap_s:
                self.since = now
            self.last = now

    def value(self, now: float) -> float:
        if self.since is None or self.last is None or now - self.last > self.gap_s:
            return 0.0
        return self.last - self.since


class WindowFeaturizer:
    """Streaming featurizer: push FrameStats, get a Window every `stride_s`."""

    def __init__(self, window_s: float = 2.0, stride_s: float = 0.5,
                 dwell_gap_s: float = 0.5):
        self.window_s = window_s
        self.stride_s = stride_s
        self.dwell_gap_s = dwell_gap_s
        self.buf: deque[FrameStats] = deque()
        self.near = Dwell(dwell_gap_s)
        self.lip = Dwell(dwell_gap_s)
        self.hair = Dwell(dwell_gap_s)
        self.next_emit: float | None = None

    def reset(self) -> None:
        self.buf.clear()
        self.near.reset()
        self.lip.reset()
        self.hair.reset()
        self.next_emit = None

    def dwell(self, now: float) -> float:
        return self.near.value(now)

    def push(self, st: FrameStats) -> Window | None:
        now = st.ts
        if self.buf and now < self.buf[-1].ts:  # clock went backwards: restart
            self.reset()
        self.buf.append(st)
        while self.buf and self.buf[0].ts < now - self.window_s:
            self.buf.popleft()
        self.near.update(now, st.near)
        self.lip.update(now, st.lip_contact)
        self.hair.update(now, st.hair_contact)
        if self.next_emit is None:
            self.next_emit = now + self.stride_s
            return None
        if now + 1e-9 >= self.next_emit:
            self.next_emit += self.stride_s
            if self.next_emit < now:  # fell behind (e.g. paused)
                self.next_emit = now + self.stride_s
            return compute_window(list(self.buf), self.dwell(now),
                                  self.lip.value(now), self.hair.value(now))
        return None
