"""Replay regression tests: landmark clips -> expected alert / no alert.

Uses synthetic clips (seeded, so stable). When real clips exist under
data/test/, they are replayed too (see test_real_clips)."""
from pathlib import Path

import numpy as np
import pytest

from noacne.config import Settings
from noacne.detector import HeuristicScorer, load_scorer
from noacne.replay import find_clips, replay_frames
from noacne.synth import Participant, demo_sequence, make_clip
from noacne.frames import frames_from_npz

ROOT = Path(__file__).resolve().parent.parent


def clips(label, n=6, seed=1000):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        p = Participant.random(f"t{i}", rng)
        out.append(make_clip(label, p, np.random.default_rng(seed + i), 10.0))
    return out


def alert_rate(label, scorer, mode="bfrb", n=6, behaviors=None):
    """Share of clips with an alert (only alerts for `behaviors`, if given)."""
    s = Settings(mode=mode)
    hits = []
    for f in clips(label, n):
        alerts = replay_frames(f, s, scorer).alerts
        hits.append(any(behaviors is None or a.behavior in behaviors for a in alerts))
    return np.mean(hits)


# Nail biting and hair pulling are contact rules (fingertip on the lips, knuckle
# at the upper lip, any hand point in the hair), so a benign pose that really
# puts a thumb on the lips for seconds may alert as nail biting by design.
# Picking (the classifier's job) must stay quiet on every benign pose, and
# poses with only brief touches must stay quiet altogether.
BENIGN = ["resting_chin", "glasses", "drinking", "eating", "none", "scratch"]


@pytest.mark.parametrize("label", BENIGN)
def test_heuristic_no_picking_on_benign(label):
    assert alert_rate(label, HeuristicScorer(), behaviors={"picking"}) <= 0.34


@pytest.mark.parametrize("label", ["glasses", "eating", "none"])
def test_brief_touches_stay_quiet(label):
    assert alert_rate(label, HeuristicScorer()) == 0.0


def test_contact_rules_need_sustained_contact():
    """A hand that keeps leaving the lips / hair never builds up enough contact time."""
    from helpers import frame_with_tip_at
    s = Settings(mode="bfrb")
    for spot in ((0.0, 0.2), (0.1, -1.0)):  # lips, top of the head
        # 1 s on, 1 s away, repeated: no alert.
        frames = [frame_with_tip_at(spot if (i // 15) % 2 == 0 else (0.0, 1.6), ts=i / 15)
                  for i in range(15 * 12)]
        assert not replay_frames(frames, s, HeuristicScorer()).alerts
        # Held for 4 s: alert.
        held = [frame_with_tip_at(spot, ts=i / 15) for i in range(15 * 4)]
        alerts = replay_frames(held, s, HeuristicScorer()).alerts
        assert [a.behavior for a in alerts] == ["nail_biting" if spot[1] > 0 else "hair"]


@pytest.mark.parametrize("label", ["hair", "nail_biting"])
def test_heuristic_alerts_on_behaviors(label):
    assert alert_rate(label, HeuristicScorer()) >= 0.5


def test_demo_sequence_rest_then_pick():
    """The rehearsed demo: 30 s chin rest -> no alert; then picking -> alert."""
    scorer = load_scorer(True)
    (_, rest), (_, pick) = demo_sequence()
    s = Settings(mode="bfrb")
    assert not replay_frames(rest, s, scorer).alerts
    r = replay_frames(pick, s, scorer)
    assert [a.behavior for a in r.alerts][:1] == ["picking"]


@pytest.mark.skipif(not (ROOT / "models" / "behavior_clf.joblib").exists(), reason="no trained model")
@pytest.mark.parametrize("label,expect", [("picking", True), ("nail_biting", True), ("hair", True),
                                          ("resting_chin", False), ("scratch", False), ("glasses", False),
                                          ("drinking", False), ("other_near_face", False), ("none", False)])
def test_classifier_on_unseen_synthetic_participants(label, expect):
    if expect:
        # Picking at the lips counts as nail biting under the contact rule.
        named = {"picking", "nail_biting"} if label == "picking" else {label}
        assert alert_rate(label, load_scorer(True), n=5, behaviors=named) >= 0.8
    else:  # no picking alerts on benign poses (nail/hair are contact rules, see above)
        assert alert_rate(label, load_scorer(True), n=5, behaviors={"picking"}) <= 0.2


@pytest.mark.skipif(not (ROOT / "data" / "test").exists(), reason="no held-out real clips in data/test/")
def test_real_clips():
    """Put held-out real clips in data/test/<participant>/<label>/*.npz."""
    scorer = load_scorer(True)
    wrong = []
    for pid, label, path in find_clips(ROOT / "data" / "test"):
        frames, _ = frames_from_npz(path)
        alerted = bool(replay_frames(frames, Settings(mode="bfrb"), scorer).alerts)
        if alerted != (label in ("picking", "nail_biting", "hair")):
            wrong.append((str(path), label, alerted))
    assert len(wrong) <= 0.15 * max(1, len(find_clips(ROOT / "data" / "test"))), wrong
