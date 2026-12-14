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


def alert_rate(label, scorer, mode="bfrb", n=6):
    s = Settings(mode=mode)
    return np.mean([bool(replay_frames(f, s, scorer).alerts) for f in clips(label, n)])


@pytest.mark.parametrize("label", ["resting_chin", "glasses", "drinking", "eating", "none", "scratch"])
def test_heuristic_quiet_on_benign(label):
    assert alert_rate(label, HeuristicScorer()) <= 0.34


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
    rate = alert_rate(label, load_scorer(True), n=5)
    assert rate >= 0.8 if expect else rate <= 0.2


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
