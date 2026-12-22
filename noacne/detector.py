"""Behavior scoring (heuristic or trained classifier) and the alert state machine."""
from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import BFRB_BEHAVIORS, Tuning
from .features import FEATURE_NAMES, Window

log = logging.getLogger(__name__)

CLASSES = ("benign", *BFRB_BEHAVIORS)


def ramp(x: float, lo: float, hi: float) -> float:
    """0 at lo, 1 at hi, linear between. Works decreasing when lo > hi."""
    if lo == hi:
        return float(x >= hi)
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


# --------------------------------------------------------------------- scorers

class HeuristicScorer:
    """Phase 1 rules from the spec, softened into 0..1 scores so they can be
    shown as bars and compared against the same thresholds as the classifier.
    All break points are starting values. (tune)"""

    name = "heuristic"

    def predict(self, f: dict[str, float]) -> dict[str, float]:
        near = ramp(f["near_frac"], 0.55, 0.75)
        other_frac = (f["mouth_frac"] + f["hairline_frac"]) / max(f["near_frac"], 1e-6)
        not_other = 1.0 - min(1.0, other_frac)

        pinch = ramp(f["pinch_min"], 0.40, 0.22)
        motion = min(ramp(f["jitter"], 0.08, 0.15), ramp(f["jitter"], 1.2, 0.8))
        motion = max(motion, ramp(f["jitter_hf"], 0.002, 0.006) * ramp(f["jitter"], 1.2, 0.8))
        manip = max(pinch, motion)
        # A still, un-pinched hand (chin or cheek resting) is the classic false alarm.
        resting = ramp(f["jitter"], 0.12, 0.06) * ramp(f["pinch_min"], 0.25, 0.45)
        many_tips = ramp(f["tips_near_mean"], 2.5, 4.0)  # whole hand on the face
        picking = (near * ramp(f["dwell_s"], 2.0, 3.0) * manip * not_other
                   * (1 - resting) * (1 - 0.7 * many_tips))

        nail = ramp(f["mouth_frac"], 0.45, 0.6) * ramp(f["dwell_s"], 2.0, 3.0)
        hair = (ramp(f["hairline_frac"], 0.45, 0.6) * ramp(f["dwell_s"], 3.0, 4.0)
                * ramp(f["jitter"], 0.08, 0.2))

        scores = {"picking": picking, "nail_biting": nail, "hair": hair}
        top = max(scores.values())
        return {"benign": 1.0 - top, **scores}


class ClassifierScorer:
    """Wraps the joblib bundle written by train.py."""

    name = "classifier"

    def __init__(self, path: str | Path):
        import joblib
        bundle = joblib.load(path)
        self.model = bundle["model"]
        self.feature_names: list[str] = bundle["feature_names"]
        self.classes: list[str] = list(bundle["classes"])
        self.version = bundle.get("version", "?")
        self.meta = bundle.get("meta", {})
        missing = set(self.feature_names) - set(FEATURE_NAMES)
        if missing:
            raise ValueError(f"model needs unknown features: {sorted(missing)}")

    def predict(self, f: dict[str, float]) -> dict[str, float]:
        x = np.array([[f[n] for n in self.feature_names]])
        p = self.model.predict_proba(x)[0]
        out = {c: 0.0 for c in CLASSES}
        for c, v in zip(self.classes, p):
            out[c] = float(v)
        return out


def personal_model_path() -> Path:
    from .config import data_dir
    return data_dir() / "behavior_clf_personal.joblib"


def load_scorer(use_classifier: bool = True, path: Path | None = None):
    """Personalized model (user data dir) > base model (models/) > heuristic."""
    from .config import models_dir
    candidates = [path] if path else [personal_model_path(), models_dir() / "behavior_clf.joblib"]
    if use_classifier:
        for p in candidates:
            if p.exists():
                try:
                    return ClassifierScorer(p)
                except Exception as e:  # corrupt / incompatible model: keep working
                    log.warning("could not load classifier %s (%s)", p, e)
    return HeuristicScorer()


def _timing(d: float, min_dwell: float) -> float:
    """Contact time -> score. Below min_dwell the score stays under the default
    threshold (0.7); once contact has lasted min_dwell it jumps above it and
    keeps rising, so the sensitivity slider effectively sets how long it waits."""
    return 0.6 * d / min_dwell if d < min_dwell else 0.75 + 0.25 * ramp(d, min_dwell, min_dwell + 2)


def nail_biting_score(f: dict[str, float], t: Tuning) -> float:
    """Fingertips on the lips, or knuckles at the upper lip, held for a while."""
    return ramp(f["lip_frac"], 0.4, 0.6) * _timing(f["lip_dwell_s"], t.nail_min_dwell_s)


def hair_score(f: dict[str, float], t: Tuning) -> float:
    """Any part of the hand in the hair, held for a while."""
    return ramp(f["hair_frac"], 0.4, 0.6) * _timing(f["hair_dwell_s"], t.hair_min_dwell_s)


def apply_contact_rules(scores: dict[str, float], f: dict[str, float], t: Tuning) -> dict[str, float]:
    """Nail biting and hair pulling come from the contact rules, not the
    classifier (it only decides picking). Adds face_touch too.

    Priorities, so the alert names one behavior:
      * fingertip on the lips or hand in the hair -> nail biting / hair
        pulling; picking is turned down
      * only a knuckle at the upper lip while the fingertips are picking
        somewhere else (curled fingers lying across the mouth) -> picking
    """
    out = dict(scores)
    tips_on_lips = ramp(f["lip_tip_frac"], 0.4, 0.6)
    contact = max(tips_on_lips, ramp(f["hair_frac"], 0.4, 0.6))
    out["picking"] = out.get("picking", 0.0) * (1.0 - contact)
    out["nail_biting"] = nail_biting_score(f, t) * (1.0 - (1.0 - tips_on_lips) * out["picking"])
    out["hair"] = hair_score(f, t)
    out["benign"] = min(out.get("benign", 1.0), 1.0 - max(out["nail_biting"], out["hair"]))
    out["face_touch"] = face_touch_score(f, t)
    return out


def face_touch_score(f: dict[str, float], t: Tuning) -> float:
    """Skincare mode: any sustained fingertip contact, minus obvious benign cases."""
    min_dwell = t.face_touch_min_dwell_s
    if f["glasses_frac"] > 0.6:
        min_dwell = max(min_dwell, t.glasses_max_s)  # adjusting glasses
    if f["tip_v_mean"] > 0.05 and f["openness_mean"] < 1.25:
        min_dwell = max(min_dwell, t.drinking_max_s)  # closed grip at mouth: a mug
    return ramp(f["near_frac"], 0.5, 0.7) * _timing(f["dwell_s"], min_dwell)


# --------------------------------------------------------------- alert engine

@dataclass
class Episode:
    start_ts: float
    behavior: str
    end_ts: float = 0.0
    peak_conf: float = 0.0
    alerted: bool = False
    alert_ts: float | None = None
    escalated: bool = False
    alert_behavior: str | None = None  # behavior named by the latest alert
    feedback: str | None = None
    active_app: str | None = None
    db_id: int | None = None
    last_active: float = 0.0
    regions: Counter = field(default_factory=Counter)
    alert_vector: np.ndarray | None = None  # features of the window that alerted

    @property
    def region(self) -> str | None:
        return self.regions.most_common(1)[0][0] if self.regions else None


@dataclass
class Event:
    kind: str  # "alert" | "escalate" | "episode_end"
    ts: float
    behavior: str
    confidence: float = 0.0
    region: str | None = None
    episode: Episode | None = None


class AlertEngine:
    """Turns per-window scores into alerts and logged episodes.

    * alert when a behavior stays at or above its threshold for N windows
    * cooldown after each alert (shorter for face_touch)
    * one stronger nudge if it continues `escalate_after_s` after the alert
    * an episode ends after `episode_gap_s` without the behavior
    """

    def __init__(self, tuning: Tuning, threshold_fn, bfrb_enabled: set[str],
                 face_touch: bool):
        self.t = tuning
        self.threshold_fn = threshold_fn
        self.bfrb_enabled = set(bfrb_enabled)
        self.face_touch = face_touch
        self.streak: Counter = Counter()
        self.cooldown_until = 0.0
        self.episode: Episode | None = None
        self.last_alerted: Episode | None = None

    def configure(self, bfrb_enabled: set[str], face_touch: bool) -> None:
        self.bfrb_enabled = set(bfrb_enabled)
        self.face_touch = face_touch

    def _need(self, b: str) -> int:
        return self.t.face_touch_consecutive if b == "face_touch" else self.t.consecutive

    def update(self, win: Window, scores: dict[str, float]) -> list[Event]:
        now = win.ts
        f = win.features
        events: list[Event] = []
        active = dict.fromkeys(self.bfrb_enabled, 0.0)
        for b in self.bfrb_enabled:
            active[b] = scores.get(b, 0.0)
        if self.face_touch:
            active["face_touch"] = scores.get("face_touch", 0.0)

        for b, s in active.items():
            self.streak[b] = self.streak[b] + 1 if s >= self.threshold_fn(b) else 0
        for b in list(self.streak):
            if b not in active:
                self.streak[b] = 0
        confirmed = [b for b in active if self.streak[b] >= self._need(b)]
        bfrb = [b for b in confirmed if b != "face_touch"]
        best = max(bfrb, key=lambda b: active[b]) if bfrb else (confirmed[0] if confirmed else None)

        ep = self.episode
        if ep is None and best is not None:
            lead = max(f["dwell_s"], (self.streak[best] - 1) * self.t.stride_s)
            ep = self.episode = Episode(start_ts=now - lead, behavior=best, last_active=now)
        if ep is not None:
            if best is not None and best != "face_touch" and ep.behavior == "face_touch":
                ep.behavior = best  # upgrade: touching turned out to be picking etc.
            conf = active.get(ep.behavior, 0.0)
            still = (best is not None) or (
                f["near_frac"] >= 0.3 and conf >= self.threshold_fn(ep.behavior) - 0.2)
            if ep.behavior == "face_touch":
                still = still or f["near_frac"] >= 0.5
            if still:
                ep.last_active = now
                ep.peak_conf = max(ep.peak_conf, conf)
                if win.main_region:
                    ep.regions[win.main_region] += 1

            # Touching first, then it turns out to be picking (both modes on):
            # one more specific alert, without waiting out the short
            # face-touch cooldown.
            upgrade = (best is not None and best != "face_touch" and ep.alert_behavior == "face_touch"
                       and ep.alert_ts is not None and now - ep.alert_ts >= 2.0)
            if best is not None and (now >= self.cooldown_until or upgrade):
                ep.alerted = True
                ep.alert_ts = now
                ep.alert_behavior = best
                ep.alert_vector = win.vector
                cd = self.t.face_touch_cooldown_s if best == "face_touch" else self.t.cooldown_s
                self.cooldown_until = now + cd
                self.last_alerted = ep
                events.append(Event("alert", now, best, active[best], win.main_region, ep))
            elif (ep.alerted and not ep.escalated and still and ep.alert_ts is not None
                  and now - ep.alert_ts >= self.t.escalate_after_s):
                ep.escalated = True
                events.append(Event("escalate", now, ep.behavior, conf, win.main_region, ep))

            if now - ep.last_active >= self.t.episode_gap_s:
                events.append(self._end(ep))
        return events

    def _end(self, ep: Episode) -> Event:
        ep.end_ts = max(ep.last_active, ep.start_ts)
        self.episode = None
        return Event("episode_end", ep.end_ts, ep.behavior, ep.peak_conf, ep.region, ep)

    def flush(self) -> list[Event]:
        """End any open episode (pause, quit)."""
        self.streak.clear()
        return [self._end(self.episode)] if self.episode else []

    def false_alarm(self, now: float) -> Episode | None:
        """User said the last alert was wrong. Returns that episode (if any) and
        keeps things quiet for a full cooldown."""
        ep = self.last_alerted
        if ep is None:
            return None
        ep.feedback = "false_alarm"
        self.cooldown_until = max(self.cooldown_until, now + self.t.cooldown_s)
        self.streak.clear()
        return ep
