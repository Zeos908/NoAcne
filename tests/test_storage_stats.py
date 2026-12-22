import csv
import time
from datetime import datetime, timedelta

import numpy as np

from noacne import stats
from noacne.camera import in_focus_hours
from noacne.config import Settings, sensitivity_to_threshold, threshold_to_sensitivity
from noacne.detector import Episode
from noacne.frames import frames_from_npz, frames_to_npz
from noacne.storage import Storage
from helpers import frame_no_hand, frame_with_tip_at


def test_episodes_persist_and_export(tmp_path):
    db = tmp_path / "a.sqlite"
    st = Storage(db)
    now = time.time()
    ep = Episode(start_ts=now - 10, behavior="picking", end_ts=now, peak_conf=0.8, alerted=True,
                 alert_ts=now - 7)
    ep.regions["chin"] += 1
    st.save_episode(ep)
    st.add_episode(now - 100, now - 90, "face_touch", "nose", 0.9, False)
    st.close()
    st = Storage(db)  # survives a restart
    rows = st.episodes()
    assert [r["behavior"] for r in rows] == ["face_touch", "picking"]
    st.set_feedback(ep.db_id, "false_alarm")
    assert st.episodes()[1]["feedback"] == "false_alarm"
    n = st.export_csv(tmp_path / "e.csv")
    assert n == 2
    with open(tmp_path / "e.csv", newline="") as f:
        lines = list(csv.reader(f))
    assert lines[0][3] == "behavior" and len(lines) == 3


def test_feedback_samples_and_delete(tmp_path):
    st = Storage(tmp_path / "b.sqlite")
    st.add_feedback_sample(["a", "b"], np.array([1.0, 2.0]), "benign")
    assert st.feedback_samples() == [(["a", "b"], [1.0, 2.0], "benign")]
    sid = st.start_session(100.0)
    st.end_session(sid, 160.0)
    assert st.monitored_seconds(0, 1000) == 60.0
    st.add_episode(1, 2, "hair", alerted=False)
    st.delete_all()
    assert st.episodes() == [] and st.feedback_count() == 0


def test_stats():
    now = datetime(2026, 3, 11, 20, 0)  # a Wednesday
    eps = []
    for d in range(14):
        for k in range(8 if d >= 7 else 10):  # recent week calmer
            s = (now - timedelta(days=d, hours=k % 5)).timestamp()
            eps.append({"start_ts": s, "end_ts": s + 30, "alerted": 1, "alert_ts": s + 25,
                        "behavior": "picking", "region": "chin"})
    today = stats.today_summary(eps, now)
    assert today["episodes"] == 10 and today["ended_after_nudge"] == 10
    dates, counts = stats.daily_counts(eps, 7, now)
    assert len(counts) == 7 and counts[-1] == 10
    assert stats.heatmap(eps).sum() == len(eps)
    msg = stats.week_comparison([e for e in eps], now)
    assert msg is not None and "bad" not in msg.lower()


def test_comparison_is_never_judgmental():
    now = datetime(2026, 3, 11, 20, 0)
    for this, last in ((10, 5), (5, 10), (5, 5), (3, 0)):
        eps = [{"start_ts": (now - timedelta(days=1)).timestamp()}] * this
        eps += [{"start_ts": (now - timedelta(days=9)).timestamp()}] * last
        msg = (stats.week_comparison(eps, now) or "").lower()
        for word in ("bad", "caught", "failed", "worse", "score", "grade"):
            assert word not in msg


def test_focus_hours():
    s = Settings(focus_enabled=True, focus_days=[0, 1, 2, 3, 4], focus_start="15:00", focus_end="23:00")
    assert in_focus_hours(s, datetime(2026, 3, 11, 16, 0))  # Wed
    assert not in_focus_hours(s, datetime(2026, 3, 11, 10, 0))
    assert not in_focus_hours(s, datetime(2026, 3, 14, 16, 0))  # Sat
    night = Settings(focus_enabled=True, focus_days=[4], focus_start="21:00", focus_end="02:00")
    assert in_focus_hours(night, datetime(2026, 3, 13, 22, 0))  # Fri night
    assert in_focus_hours(night, datetime(2026, 3, 14, 1, 0))  # after midnight belongs to Fri
    assert not in_focus_hours(night, datetime(2026, 3, 15, 1, 0))
    assert in_focus_hours(Settings(focus_enabled=False))


def test_sensitivity_mapping_roundtrip():
    assert sensitivity_to_threshold(0) == 0.9 and sensitivity_to_threshold(100) == 0.5
    for t in (0.5, 0.6, 0.7, 0.9):
        assert abs(sensitivity_to_threshold(threshold_to_sensitivity(t)) - t) < 0.005


def test_settings_save_load():
    s = Settings(mode="skin")
    s.thresholds["hair"] = 0.8
    s.save()
    s2 = Settings.load()
    assert s2.mode == "skin" and s2.thresholds["hair"] == 0.8
    assert "picking" in s2.thresholds


def test_npz_roundtrip_has_no_pixels(tmp_path):
    frames = [frame_with_tip_at((0.3, 0), ts=0.0), frame_no_hand(ts=0.1)]
    frames[1].face = None
    p = tmp_path / "c.npz"
    frames_to_npz(frames, p, {"label": "picking"})
    back, meta = frames_from_npz(p)
    assert meta["label"] == "picking"
    assert np.allclose(back[0].face, frames[0].face) and back[1].face is None
    assert back[0].hands[0].handedness == "Right" and len(back[1].hands) == 0
    keys = set(np.load(p).files)
    assert keys == {"ts", "size", "face", "face_ok", "face_stale", "hands", "hand_ok", "handed",
                    "pose", "pose_ok", "meta"}  # landmarks only


def test_camera_labels_and_fallback():
    from noacne.platform_win import IS_WINDOWS, camera_labels, camera_names
    assert camera_labels(["Integrated Webcam", "", "USB Camera", "USB Camera"]) == [
        "Integrated Webcam", "Camera 1", "USB Camera", "USB Camera (2)"]
    if not IS_WINDOWS:
        assert camera_names() == []
