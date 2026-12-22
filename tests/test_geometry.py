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


def _frame_with_pose(wrists_uv, hands=()):
    """Face + body pose whose hand points (wrist, pinky, index, thumb) sit at wrists_uv."""
    from noacne.frames import FrameData
    from helpers import uv_to_px
    fpx, _ = face_px()
    pose = np.full((33, 4), np.nan, dtype=np.float32)
    for side, uv in zip(((15, 17, 19, 21), (16, 18, 20, 22)), wrists_uv):
        px = uv_to_px(np.array([uv]))[0]
        for k, i in enumerate(side):
            pose[i, :2] = (px + np.array([4.0 * k, -3.0 * k])) / np.array([W, H])
            pose[i, 2:] = (0.0, 0.6)
    return FrameData(0.0, W, H, norm(fpx), False, list(hands), pose)


def test_pose_fallback_finds_hands_on_head():
    # Both hands on the head, hand model found nothing (the real case from a webcam test).
    st = frame_stats(_frame_with_pose([(-0.74, -0.50), (0.65, -0.46)]))
    assert st.hair_contact and st.pose_hair
    # Wrists down at the chin / on the desk: no hair contact.
    st = frame_stats(_frame_with_pose([(-0.4, 0.5), (0.4, 1.8)]))
    assert not st.hair_contact and not st.pose_hair


def test_pose_fallback_skips_hands_the_hand_model_found():
    from helpers import frame_with_tip_at
    hand = frame_with_tip_at((0.3, -0.05), anchor=0).hands[0]  # wrist on the cheek
    wrist_uv = (0.3, -0.05)
    # Pose wrist on the side of the head, but the hand model already has that hand.
    st = frame_stats(_frame_with_pose([(0.62, -0.4), (0.0, 2.0)], hands=[
        frame_with_tip_at((0.62, -0.4), anchor=0).hands[0]]))
    assert not st.pose_hair
    st = frame_stats(_frame_with_pose([wrist_uv, (0.0, 2.0)], hands=[hand]))
    assert not st.pose_hair


def test_pose_round_trips_through_npz(tmp_path):
    from noacne.frames import frames_from_npz, frames_to_npz
    fr = _frame_with_pose([(-0.74, -0.50), (0.65, -0.46)])
    frames_to_npz([fr, frame_no_hand(ts=0.1)], tmp_path / "c.npz")
    back, _ = frames_from_npz(tmp_path / "c.npz")
    assert back[0].pose is not None and np.allclose(back[0].pose, fr.pose, equal_nan=True)
    assert back[1].pose is None


def test_curled_fingertips_behind_knuckles_dont_count():
    """Fist under the chin: the knuckles touch, the curled fingertips only look close."""
    from noacne.geometry import hidden_tips
    fist = hand_pose({k: 0.9 for k in ("index", "middle", "ring", "pinky")}, thumb="tuck")
    up = lambda p: (lambda i: -p[i, 1])  # noqa: E731  face is above the hand: higher = closer
    assert hidden_tips(fist, up(fist)) == {8, 12, 16, 20}
    # An extended finger pointing at the face is touching with its tip.
    point = hand_pose({"index": 0.1, "middle": 0.9, "ring": 0.9, "pinky": 0.9}, thumb="tuck")
    assert 8 not in hidden_tips(point, up(point))
    # A pinching (bent, not curled) index finger still counts, as in picking.
    pinch = hand_pose({"index": 0.4, "middle": 0.7, "ring": 0.8, "pinky": 0.8}, thumb="pinch")
    assert 8 not in hidden_tips(pinch, up(pinch))


def test_tips_curled_toward_camera_in_front_of_face_dont_count():
    """Chin resting on curled fingers: the tips curl toward the camera, in front
    of the face, with the knuckles between them and the face (depth check)."""
    from noacne.geometry import hidden_tips
    fist = hand_pose({k: 0.9 for k in ("index", "middle", "ring", "pinky")}, thumb="tuck")
    flat = lambda i: 0.0  # noqa: E731  all at the same 2D closeness (overlapping the face)
    # hand_pose curls fingers toward the camera (-z): knuckles are further back.
    assert {8, 12, 16, 20} <= hidden_tips(fist, flat, z_tol_px=0.05)
    assert hidden_tips(fist, flat) == set()  # no depth info: nothing hidden


def test_fist_is_not_a_pinch():
    from noacne.geometry import hand_metrics
    fist = hand_pose({k: 0.95 for k in ("index", "middle", "ring", "pinky")}, thumb="tuck")[:, :2]
    _, pinch, _ = hand_metrics(fist, hidden={8, 12})
    assert np.isnan(pinch)
    _, pinch, _ = hand_metrics(fist)
    assert np.isfinite(pinch)


def _thumb_bite_frame():
    """Biting the thumbnail behind the hand: fingers curled in front of the
    mouth, the thumb bent with its tip at the lips and its own knuckles further
    from the camera than the tip (the thumb's base sits deep in the palm)."""
    from helpers import face_px, uv_to_px
    from noacne.frames import FrameData, Hand
    from noacne.synth import place_hand
    pose = hand_pose({k: 0.85 for k in ("index", "middle", "ring", "pinky")}, thumb="tuck")
    pose[2] = (-0.45, -0.42, 0.20)
    pose[3] = (-0.45, -0.75, 0.15)
    pose[4] = (-0.40, -0.55, -0.10)
    fpx, _ = face_px()
    hpx = place_hand(pose, 4, uv_to_px((0.0, 0.2)), -np.pi / 2, 160 * 0.65, False)
    return FrameData(0.0, W, H, norm(fpx), False, [Hand(norm(hpx[:, :2], hpx[:, 2] / W), "Right")])


def test_thumbnail_bitten_behind_the_hand_counts():
    from noacne.geometry import FINGER_CHAIN, hand_3d, hidden_tips
    fr = _thumb_bite_frame()
    h3 = hand_3d(fr.hands[0].landmarks, W, H)
    # The pose really is the tricky case: a curled thumb, knuckles behind its tip.
    base, (ip,) = FINGER_CHAIN[4]
    assert h3[base, 2] > h3[4, 2] + 0.05 * 160
    assert 4 in hidden_tips(h3, lambda i: 0.0, z_tol_px=0.05 * 160)
    # ... but at the lips the thumb is the part that bites, so it counts.
    assert frame_stats(fr).lip_tip_contact
