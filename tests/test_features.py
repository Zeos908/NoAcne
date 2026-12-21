import numpy as np
import pytest

from noacne.features import FEATURE_NAMES, RULE_FEATURES, WindowFeaturizer, compute_window
from noacne.frames import FrameData
from noacne.geometry import frame_stats
from noacne.pipeline import FaceHold, Pipeline, windows_from_frames
from noacne.config import Settings
from helpers import frame_no_hand, frame_with_tip_at


def seq(uv_fn, seconds=6.0, fps=15.0, **kw):
    return [frame_with_tip_at(uv_fn(i / fps), ts=i / fps, **kw) for i in range(int(seconds * fps))]


def test_feature_vector_complete_and_finite():
    ws = windows_from_frames(seq(lambda t: (0.3, -0.05)))
    assert ws, "expected windows"
    for w in ws:
        assert set(w.features) == set(FEATURE_NAMES) | set(RULE_FEATURES)
        assert np.all(np.isfinite(w.vector))


def test_window_stride_and_length():
    frames = seq(lambda t: (0.3, -0.05), seconds=6.0)
    ws = windows_from_frames(frames)
    # first full window at 2.0 s, then every 0.5 s up to 6 s
    assert len(ws) == pytest.approx(9, abs=1)
    assert np.allclose(np.diff([w.ts for w in ws]), 0.5, atol=0.07)


def test_constant_contact_features():
    ws = windows_from_frames(seq(lambda t: (0.3, -0.05)))
    f = ws[-1].features
    assert f["near_frac"] == pytest.approx(1.0)
    assert f["region_left_cheek"] == pytest.approx(1.0)
    assert f["region_repeat"] == pytest.approx(1.0)
    assert f["dwell_s"] > 5.0
    assert f["jitter"] < 0.01 and f["spot_spread"] < 0.01
    assert ws[-1].main_region == "left_cheek"


def test_jitter_detects_small_fast_motion():
    still = windows_from_frames(seq(lambda t: (0.3, -0.05)))[-1].features
    moving = windows_from_frames(seq(lambda t: (0.3 + 0.015 * np.sin(2 * np.pi * 4 * t), -0.05)))[-1].features
    assert moving["jitter"] > still["jitter"] + 0.1
    assert moving["jitter_hf"] > 0.005 > still["jitter_hf"]


def test_mouth_and_hairline_fractions():
    f = windows_from_frames(seq(lambda t: (0.02, 0.2)))[-1].features
    assert f["mouth_frac"] == pytest.approx(1.0)
    f = windows_from_frames(seq(lambda t: (0.1, -0.95)))[-1].features
    assert f["hairline_frac"] == pytest.approx(1.0)


def test_dwell_resets_after_hand_leaves():
    fps = 15
    frames = [frame_with_tip_at((0.3, 0), ts=i / fps) for i in range(4 * fps)]
    frames += [frame_no_hand(ts=4 + i / fps) for i in range(2 * fps)]
    frames += [frame_with_tip_at((0.3, 0), ts=6 + i / fps) for i in range(1 * fps)]
    fz = WindowFeaturizer()
    out = [w for f in frames if (w := fz.push(frame_stats(f))) is not None]
    assert max(w.features["dwell_s"] for w in out if w.ts < 4.1) > 3.5
    assert out[-1].features["dwell_s"] < 1.1


def test_face_hold_reuses_face_while_hand_near():
    fps = 15
    frames = [frame_with_tip_at((0.3, 0), ts=i / fps) for i in range(fps)]
    frames += [frame_with_tip_at((0.3, 0), ts=1 + i / fps, face=False) for i in range(fps)]  # occluded 1 s
    frames += [frame_with_tip_at((0.3, 0), ts=2 + i / fps, face=False) for i in range(2 * fps)]  # too long
    hold = FaceHold(2.0)
    stats = []
    for f in frames:
        st = frame_stats(hold.apply(f))
        hold.observe(st)
        stats.append(st)
    assert all(s.near for s in stats[fps:2 * fps]), "face should be held while occluded"
    assert all(s.face_stale for s in stats[fps:2 * fps])
    assert not stats[-1].valid, "hold expires after ~2 s"


def test_face_hold_not_used_when_hand_was_far():
    fps = 15
    frames = [frame_with_tip_at((0.0, 2.0), ts=i / fps) for i in range(fps)]
    frames += [frame_with_tip_at((0.0, 2.0), ts=1 + i / fps, face=False) for i in range(5)]
    hold = FaceHold(2.0)
    for f in frames:
        st = frame_stats(hold.apply(f))
        hold.observe(st)
    assert not st.valid


def test_empty_window_is_benign_shaped():
    w = compute_window([], 0.0)
    assert w.features["near_frac"] == 0 and w.main_region is None


def test_hair_dwell_builds_up_while_hand_in_hair():
    ws = windows_from_frames(seq(lambda t: (0.1, -1.0), seconds=5.0))
    assert ws[-1].features["hair_frac"] == 1.0
    assert ws[-1].features["hair_dwell_s"] > 4.0
    assert ws[-1].features["lip_dwell_s"] == 0.0
