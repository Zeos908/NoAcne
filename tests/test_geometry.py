import numpy as np
import pytest

from noacne.geometry import (EDGE_A, EDGE_B, NOSE_TIP, face_frame, frame_stats, hand_metrics,
                            is_glasses_zone, region_of)
from noacne.synth import face_template, hand_pose
from helpers import H, W, face_px, frame_no_hand, frame_with_tip_at, norm


def test_template_landmarks_where_expected():
    """The verified indices land where the docs say (face-local units)."""
    t = face_template()
    assert np.allclose(t[NOSE_TIP, :2], 0, atol=1e-6)
    assert t[10, 1] < -0.6 and t[152, 1] > 0.55  # forehead top above, chin below
    assert abs(np.linalg.norm(t[EDGE_B, :2] - t[EDGE_A, :2]) - 1.0) < 1e-3
    assert t[263, 0] > 0 > t[33, 0]  # u axis points from 33 to 263


@pytest.mark.parametrize("fw,roll,center", [(120, 0, (320, 240)), (220, 0, (200, 260)),
                                            (160, 12, (330, 230)), (160, -15, (400, 250))])
def test_face_frame_normalizes_scale_rotation_position(fw, roll, center):
    fpx, _ = face_px(center, fw, roll)
    ff = face_frame(norm(fpx), W, H)
    assert ff.face_width == pytest.approx(fw, rel=1e-3)
    uv = ff.to_local(ff.mesh_px)
    assert np.allclose(uv, face_template()[:, :2], atol=1e-3)
    back = ff.to_image(uv)
    assert np.allclose(back, ff.mesh_px, atol=1e-6)


@pytest.mark.parametrize("uv,region", [
    ((0.0, -0.55), "forehead"), ((0.0, -0.95), "hairline_scalp"), ((0.58, -0.4), "hairline_scalp"),
    ((0.15, -0.30), "eyebrows"), ((0.3, -0.05), "left_cheek"), ((-0.3, -0.05), "right_cheek"),
    ((0.0, -0.05), "nose"), ((0.05, 0.2), "mouth"), ((0.0, 0.55), "chin"), ((0.42, 0.3), "jaw"),
])
def test_regions(uv, region):
    assert region_of(*uv) == region


@pytest.mark.parametrize("roll", [0, 15, -15])
def test_regions_stable_under_head_tilt(roll):
    for uv, region in [((0.3, -0.05), "left_cheek"), ((0.0, 0.55), "chin"), ((0.05, 0.2), "mouth")]:
        st = frame_stats(frame_with_tip_at(uv, roll_deg=roll))
        assert st.region == region
        assert st.near


def test_distance_inside_zero_outside_scaled():
    st = frame_stats(frame_with_tip_at((0.3, -0.05)))
    assert st.min_dist == 0.0 and st.near
    far = frame_stats(frame_with_tip_at((0.0, 1.6)))  # well below the chin
    assert far.min_dist > 0.5 and not far.near
    # distance is in face widths: same layout at another scale gives the same number
    a = frame_stats(frame_with_tip_at((0.0, 1.2), fw=120)).min_dist
    b = frame_stats(frame_with_tip_at((0.0, 1.2), fw=200)).min_dist
    assert a == pytest.approx(b, abs=0.03)


def test_scalp_counts_as_near():
    st = frame_stats(frame_with_tip_at((0.1, -1.0)))
    assert st.near and st.region == "hairline_scalp"


def test_pinch_and_openness():
    pinch = hand_pose({"index": 0.35, "middle": 0.8, "ring": 0.8, "pinky": 0.8}, thumb="pinch", pinch_gap=0.03)
    open_ = hand_pose({k: 0.0 for k in ("index", "middle", "ring", "pinky")}, thumb="out")
    fist = hand_pose({k: 1.0 for k in ("index", "middle", "ring", "pinky")}, thumb="tuck")
    _, p_pinch, _ = hand_metrics(pinch[:, :2] * 80)
    _, p_open, o_open = hand_metrics(open_[:, :2] * 80)
    _, _, o_fist = hand_metrics(fist[:, :2] * 80)
    assert p_pinch < 0.15 < 0.4 < p_open
    assert o_open > 1.5 > 1.1 > o_fist


def test_no_face_or_no_hand():
    st = frame_stats(frame_with_tip_at((0.3, 0), face=False))
    assert not st.valid
    st = frame_stats(frame_no_hand())
    assert st.valid and st.tip_uv is None and not st.near


def test_glasses_zone():
    assert is_glasses_zone(0.0, -0.3) and is_glasses_zone(0.45, -0.3)
    assert not is_glasses_zone(0.3, 0.0)


def _ff_and_hand(fr):
    from noacne.geometry import to_pixels
    ff = face_frame(fr.face, fr.width, fr.height)
    return ff, to_pixels(fr.hands[0].landmarks, fr.width, fr.height)


def test_lip_contact_fingertip_and_knuckle():
    from noacne.geometry import lip_contact
    assert frame_stats(frame_with_tip_at((0.0, 0.2))).lip_contact  # fingertip on the lips
    assert frame_stats(frame_with_tip_at((0.15, 0.3))).lip_contact  # lower lip, off-center
    # Knuckle at the upper lip with the fingertip check switched off.
    fist = hand_pose({k: 0.9 for k in ("index", "middle", "ring", "pinky")}, thumb="tuck")
    ff, hpx = _ff_and_hand(frame_with_tip_at((0.0, 0.08), pose=fist, anchor=10))
    assert lip_contact(ff, hpx, tip_thr=-1.0)[1]
    ff, hpx = _ff_and_hand(frame_with_tip_at((0.0, 0.62), pose=fist, anchor=10))  # under the chin
    assert not any(lip_contact(ff, hpx, tip_thr=-1.0))
    st = frame_stats(frame_with_tip_at((0.0, 0.6)))  # fingers up, tip at the chin
    assert not st.lip_contact and not st.hair_contact


def test_hair_contact_any_part_of_hand():
    assert frame_stats(frame_with_tip_at((0.1, -1.0))).hair_contact  # top of the head
    assert frame_stats(frame_with_tip_at((0.6, -0.4))).hair_contact  # side of the head
    # Only the palm/wrist in the hair (fingertips elsewhere) still counts.
    st = frame_stats(frame_with_tip_at((0.62, -0.3), anchor=0))
    assert st.hair_contact
    # Pinching hair that sticks out ~0.3 face widths past the outline (thick/curly hair).
    assert frame_stats(frame_with_tip_at((-0.75, -0.9))).hair_contact
    assert not frame_stats(frame_with_tip_at((1.5, -0.5))).hair_contact  # beside the head, not touching
    assert not frame_stats(frame_with_tip_at((0.75, -0.1))).hair_contact  # at the ear (phone call)
    assert not frame_stats(frame_with_tip_at((0.3, -0.05))).hair_contact  # cheek
