from noacne.config import Settings, Tuning
from noacne.detector import AlertEngine, HeuristicScorer, face_touch_score, ramp
from noacne.features import FEATURE_NAMES, RULE_FEATURES, Window


def win(ts, **f):
    base = {n: 0.0 for n in FEATURE_NAMES + RULE_FEATURES}
    base.update(dict(pinch_mean=1.0, pinch_min=1.0, openness_mean=1.5, wrist_v_mean=2.0))
    base.update(f)
    return Window(ts, base, "left_cheek" if base["near_frac"] > 0 else None, 30)


def engine(face_touch=False, bfrb=("picking", "nail_biting", "hair"), thr=0.7):
    t = Tuning()
    return AlertEngine(t, lambda b: thr, set(bfrb), face_touch), t


def run(eng, scores_fn, t0=0.0, t1=60.0, stride=0.5, **f):
    events = []
    t = t0
    while t <= t1 + 1e-9:
        sc = scores_fn(t)
        events += [(t, e) for e in eng.update(win(t, near_frac=1.0 if max(sc.values()) > 0.3 else 0.0,
                                                  dwell_s=t, **f), sc)]
        t += stride
    return events


def picking_until(t_end):
    return lambda t: {"benign": 0.1, "picking": 0.9 if t <= t_end else 0.0, "nail_biting": 0, "hair": 0,
                      "face_touch": 0}


def test_ramp():
    assert ramp(0, 0, 1) == 0 and ramp(1, 0, 1) == 1 and ramp(0.5, 0, 1) == 0.5
    assert ramp(0.1, 0.4, 0.2) == 1 and ramp(0.5, 0.4, 0.2) == 0


def test_alert_after_three_consecutive_windows():
    eng, _ = engine()
    ev = run(eng, picking_until(100), t1=5)
    alerts = [(t, e) for t, e in ev if e.kind == "alert"]
    assert len(alerts) == 1
    assert alerts[0][0] == 1.0  # windows at 0, 0.5, 1.0


def test_no_alert_for_two_windows():
    eng, _ = engine()
    ev = run(eng, lambda t: {"picking": 0.9 if t in (1.0, 1.5) else 0.0}, t1=10)
    assert not [e for _, e in ev if e.kind == "alert"]


def test_cooldown_and_escalation():
    eng, t = engine()
    ev = run(eng, picking_until(100), t1=45)
    kinds = [(round(tt, 1), e.kind) for tt, e in ev]
    alerts = [tt for tt, k in kinds if k == "alert"]
    escal = [tt for tt, k in kinds if k == "escalate"]
    assert alerts[0] == 1.0
    assert escal == [1.0 + t.escalate_after_s]  # one stronger nudge only
    assert alerts[1] >= 1.0 + t.cooldown_s  # quiet until cooldown ends


def test_no_escalation_if_behavior_stops():
    eng, _ = engine()
    ev = run(eng, picking_until(5), t1=30)
    assert not [e for _, e in ev if e.kind == "escalate"]
    ends = [e for _, e in ev if e.kind == "episode_end"]
    assert len(ends) == 1
    ep = ends[0].episode
    assert ep.alerted and ep.behavior == "picking" and ep.end_ts <= 5.5
    assert ep.region == "left_cheek" and ep.peak_conf == 0.9


def test_episode_during_cooldown_logged_without_alert():
    eng, _ = engine()
    sc = lambda t: {"picking": 0.9 if (t <= 4 or 10 <= t <= 15) else 0.0}  # noqa: E731
    ev = run(eng, sc, t1=25)
    eps = [e.episode for _, e in ev if e.kind == "episode_end"]
    assert len(eps) == 2
    assert eps[0].alerted and not eps[1].alerted


def test_disabled_behavior_never_alerts():
    eng, _ = engine(bfrb=("hair",))
    ev = run(eng, picking_until(100), t1=10)
    assert not ev


def test_false_alarm_marks_episode_and_quiets():
    eng, t = engine()
    run(eng, picking_until(3), t1=8)
    ep = eng.false_alarm(8.0)
    assert ep is not None and ep.feedback == "false_alarm"
    assert eng.cooldown_until >= 8.0 + t.cooldown_s


def test_face_touch_shorter_cooldown_and_upgrade():
    eng, t = engine(face_touch=True)
    sc = lambda tt: {"face_touch": 0.9, "picking": 0.9 if tt >= 4 else 0.0}  # noqa: E731
    ev = run(eng, sc, t1=8)
    alerts = [(tt, e.behavior) for tt, e in ev if e.kind == "alert"]
    assert alerts[0] == (0.5, "face_touch")  # 2 windows
    assert alerts[1][1] == "picking"  # one more specific alert in the same episode


def test_face_touch_score_glasses_and_drinking_need_longer():
    t = Tuning()
    base = dict(near_frac=1.0, dwell_s=1.2)
    assert face_touch_score(win(0, **base).features, t) >= 0.7
    assert face_touch_score(win(0, glasses_frac=1.0, **base).features, t) < 0.7
    drink = dict(base, tip_v_mean=0.3, openness_mean=1.0)
    assert face_touch_score(win(0, **drink).features, t) < 0.7
    assert face_touch_score(win(0, **dict(drink, dwell_s=3.2)).features, t) >= 0.7


def test_heuristic_scores_shape():
    hs = HeuristicScorer()
    s = hs.predict(win(0).features)
    assert set(s) == {"benign", "picking", "nail_biting", "hair"}
    assert s["benign"] == 1.0
    picking = hs.predict(win(0, near_frac=1.0, dwell_s=4, pinch_min=0.1, jitter=0.3,
                             tips_near_mean=1.5).features)
    assert picking["picking"] > 0.7
    resting = hs.predict(win(0, near_frac=1.0, dwell_s=30, pinch_min=0.9, jitter=0.02,
                             tips_near_mean=4.5).features)
    assert resting["picking"] < 0.2


def test_settings_threshold_with_offsets():
    s = Settings()
    s.threshold_offsets["picking"] = 0.5
    assert s.threshold("picking") == Tuning().threshold_max
    s.threshold_offsets["picking"] = 0.04
    assert abs(s.threshold("picking") - 0.74) < 1e-9


def test_contact_rules_wait_for_sustained_contact():
    from noacne.detector import apply_contact_rules, hair_score, nail_biting_score
    t = Tuning()
    assert nail_biting_score(win(0, lip_frac=1.0, lip_dwell_s=0.6 * t.nail_min_dwell_s).features, t) < 0.6
    assert nail_biting_score(win(0, lip_frac=1.0, lip_dwell_s=t.nail_min_dwell_s).features, t) >= 0.7
    assert nail_biting_score(win(0, lip_frac=0.2, lip_dwell_s=5.0).features, t) < 0.7  # brief touches
    assert hair_score(win(0, hair_frac=1.0, hair_dwell_s=1.5).features, t) < 0.7
    assert hair_score(win(0, hair_frac=1.0, hair_dwell_s=t.hair_min_dwell_s).features, t) >= 0.7
    # The rules replace the classifier's nail/hair guesses.
    clf = {"benign": 0.9, "picking": 0.05, "nail_biting": 0.03, "hair": 0.02}
    out = apply_contact_rules(clf, win(0, hair_frac=1.0, hair_dwell_s=3.0).features, t)
    assert out["hair"] >= 0.7 and out["nail_biting"] == 0.0
    assert out["benign"] <= 0.3 and "face_touch" in out


def test_lip_or_hair_contact_turns_picking_down():
    from noacne.detector import apply_contact_rules
    t = Tuning()
    clf = {"benign": 0.0, "picking": 1.0, "nail_biting": 0.0, "hair": 0.0}
    on_lips = apply_contact_rules(clf, win(0, lip_frac=1.0, lip_tip_frac=1.0, lip_dwell_s=3.0).features, t)
    assert on_lips["picking"] == 0.0 and on_lips["nail_biting"] >= 0.7
    # Only knuckles at the lip while the classifier is sure it's picking: picking wins.
    knuckles = apply_contact_rules(clf, win(0, lip_frac=1.0, lip_dwell_s=3.0).features, t)
    assert knuckles["picking"] == 1.0 and knuckles["nail_biting"] == 0.0
    # Knuckles at the lip and no picking: nail biting.
    calm = dict(clf, picking=0.0, benign=1.0)
    assert apply_contact_rules(calm, win(0, lip_frac=1.0, lip_dwell_s=3.0).features, t)["nail_biting"] >= 0.7
    in_hair = apply_contact_rules(clf, win(0, hair_frac=1.0, hair_dwell_s=3.0).features, t)
    assert in_hair["picking"] == 0.0 and in_hair["hair"] >= 0.7
    cheek = apply_contact_rules(clf, win(0).features, t)
    assert cheek["picking"] == 1.0
