"""Camera-free detection pipeline: frames -> stats -> windows -> scores -> events.

Used by the live worker, replay.py and the tests, so all three behave the same.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .config import Settings, Tuning
from .detector import AlertEngine, Event, HeuristicScorer, apply_contact_rules
from .features import Window, WindowFeaturizer
from .frames import FrameData
from .geometry import FrameStats, frame_stats


class FaceHold:
    """Occlusion fallback: a hand in front of the face often makes face
    detection fail. If that happens while a hand was near the face, keep using
    the last face for up to `hold_s` seconds (marked stale)."""

    def __init__(self, hold_s: float = 2.0, near_dist: float = 0.5):
        self.hold_s = hold_s
        self.near_dist = near_dist
        self.last_face = None
        self.last_ts = 0.0
        self.hand_was_near = False

    def apply(self, fr: FrameData) -> FrameData:
        if fr.face is not None:
            self.last_face, self.last_ts = fr.face, fr.ts
            return fr
        if (self.last_face is not None and self.hand_was_near and fr.hands
                and fr.ts - self.last_ts <= self.hold_s):
            return FrameData(fr.ts, fr.width, fr.height, self.last_face, True, fr.hands)
        return fr

    def observe(self, st: FrameStats) -> None:
        if st.valid and not st.face_stale:
            self.hand_was_near = st.min_dist < self.near_dist


def stats_for(fr: FrameData, t: Tuning) -> FrameStats:
    return frame_stats(fr, t.near_thr, t.lip_tip_thr, t.knuckle_lip_thr, t.hair_margin)


@dataclass
class Output:
    frame: FrameData
    stats: FrameStats
    window: Window | None = None
    scores: dict[str, float] | None = None
    events: list[Event] = field(default_factory=list)


class Pipeline:
    def __init__(self, settings: Settings, tuning: Tuning | None = None, scorer=None):
        self.settings = settings
        self.t = tuning or Tuning()
        self.scorer = scorer or HeuristicScorer()
        self.hold = FaceHold(self.t.face_hold_s)
        self.featurizer = WindowFeaturizer(self.t.window_s, self.t.stride_s)
        self.engine = AlertEngine(
            self.t, lambda b: self.settings.threshold(b, self.t),
            settings.bfrb_enabled(), settings.face_touch_enabled())
        self.last_scores: dict[str, float] = {}
        self.last_window: Window | None = None

    def reconfigure(self, settings: Settings) -> None:
        self.settings = settings
        self.engine.configure(settings.bfrb_enabled(), settings.face_touch_enabled())

    def reset(self) -> list[Event]:
        """Call when capture stops (pause). Ends any open episode."""
        self.featurizer.reset()
        self.hold = FaceHold(self.t.face_hold_s)
        self.last_scores = {}
        return self.engine.flush()

    def process(self, frame: FrameData) -> Output:
        fr = self.hold.apply(frame)
        st = stats_for(fr, self.t)
        self.hold.observe(st)
        out = Output(fr, st)
        win = self.featurizer.push(st)
        if win is not None:
            scores = apply_contact_rules(self.scorer.predict(win.features), win.features, self.t)
            out.window, out.scores = win, scores
            out.events = self.engine.update(win, scores)
            self.last_scores, self.last_window = scores, win
        return out

    def is_active(self, st: FrameStats) -> bool:
        """Should the camera run at the higher frame rate?"""
        return st.valid and (st.min_dist < self.t.active_dist or st.hair_contact or st.lip_contact)


def windows_from_frames(frames: list[FrameData], tuning: Tuning | None = None) -> list[Window]:
    """Batch featurization for train.py and tests. Uses the same occlusion
    fallback and featurizer as the live pipeline. Windows from the first
    `window_s` seconds (not yet full) are skipped."""
    t = tuning or Tuning()
    hold = FaceHold(t.face_hold_s)
    fz = WindowFeaturizer(t.window_s, t.stride_s)
    out = []
    for fr in frames:
        st = stats_for(hold.apply(fr), t)
        hold.observe(st)
        w = fz.push(st)
        if w is not None and fr.ts - frames[0].ts >= t.window_s - 1e-6:
            out.append(w)
    return out
