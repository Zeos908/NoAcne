"""Fill a SEPARATE sample database with a realistic, made-up two weeks of
episodes so the dashboard isn't empty during a demo.

    python scripts/seed_demo_data.py          # create / replace sample data
    python scripts/seed_demo_data.py --clear  # delete the sample database

The app shows this data only while Settings > Privacy > "Show sample data"
is on, with a clear SAMPLE DATA banner. Your real data is never touched.
"""
import argparse
import random
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from noacne.storage import Storage, sample_db_path  # noqa: E402

BEHAVIORS = [("picking", 0.45), ("face_touch", 0.30), ("nail_biting", 0.15), ("hair", 0.10)]
REGIONS = {
    "picking": [("left_cheek", 3), ("right_cheek", 3), ("chin", 2), ("forehead", 1), ("jaw", 1), ("nose", 1)],
    "face_touch": [("chin", 3), ("left_cheek", 2), ("right_cheek", 2), ("forehead", 1), ("nose", 1)],
    "nail_biting": [("mouth", 1)],
    "hair": [("hairline_scalp", 1)],
}
APPS = [("chrome.exe", 4), ("Code.exe", 3), ("Discord.exe", 2), ("WINWORD.EXE", 2), ("Zoom.exe", 1)]
HOUR_WEIGHTS = {h: w for h, w in zip(range(24), [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 1, 2, 3, 4, 5, 5,
                                                   3, 3, 5, 6, 5, 2])}


def pick(items):
    names, weights = zip(*items)
    return random.choices(names, weights)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clear", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    path = sample_db_path()
    if path.exists():
        path.unlink()
    if a.clear:
        print("sample data removed")
        return
    random.seed(a.seed)
    st = Storage(path)
    now = datetime.now()
    n = 0
    for back in range(13, -1, -1):  # two weeks, the recent one a bit calmer
        day = (now - timedelta(days=back)).date()
        weekend = day.weekday() >= 5
        base = 9 if back >= 7 else 8
        count = max(1, int(random.gauss(base * (0.7 if weekend else 1.0), 2)))
        hours = [h for h in range(24) for _ in range(HOUR_WEIGHTS[h])]
        for _ in range(count):
            h = random.choice(hours)
            start = datetime.combine(day, datetime.min.time()) + timedelta(hours=h, minutes=random.randint(0, 59),
                                                                          seconds=random.randint(0, 59))
            if start > now:
                continue
            b = pick(BEHAVIORS)
            dur = random.uniform(3, 12) if b == "face_touch" else random.lognormvariate(3.0, 0.6)
            s = start.timestamp()
            alerted = random.random() < 0.85
            alert_ts = s + (1.5 if b == "face_touch" else 3.0) if alerted else None
            end = s + dur
            if alerted and random.random() < 0.6:  # stopped soon after the nudge
                end = min(end, alert_ts + random.uniform(1, 9))
            fb = random.choices([None, "confirmed", "false_alarm"], [0.8, 0.15, 0.05])[0] if alerted else None
            st.add_episode(s, end, b, pick(REGIONS[b]), round(random.uniform(0.72, 0.98), 2),
                           alerted, fb, pick(APPS), alert_ts)
            n += 1
    st.close()
    print(f"wrote {n} SAMPLE episodes to {path}")
    print("Turn on Settings > Privacy > 'Show sample data' to see them in the dashboard.")


if __name__ == "__main__":
    main()
