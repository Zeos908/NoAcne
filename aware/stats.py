"""Pure functions that turn episode rows into dashboard numbers (testable)."""
from __future__ import annotations

from collections import Counter
from datetime import date, datetime, timedelta

import numpy as np


def _day(ts: float) -> date:
    return datetime.fromtimestamp(ts).date()


def today_summary(episodes: list[dict], now: datetime | None = None) -> dict:
    now = now or datetime.now()
    today = [e for e in episodes if _day(e["start_ts"]) == now.date()]
    minutes = sum(max(0.0, e["end_ts"] - e["start_ts"]) for e in today) / 60
    nudged = [e for e in today if e["alerted"] and e.get("alert_ts") is not None]
    quick = sum(1 for e in nudged if e["end_ts"] - e["alert_ts"] <= 10)
    return {"episodes": len(today), "minutes": minutes, "nudged": len(nudged),
            "ended_after_nudge": quick}


def daily_counts(episodes: list[dict], days: int, now: datetime | None = None) -> tuple[list[date], list[int]]:
    now = now or datetime.now()
    start = now.date() - timedelta(days=days - 1)
    dates = [start + timedelta(days=i) for i in range(days)]
    c = Counter(_day(e["start_ts"]) for e in episodes)
    return dates, [c.get(d, 0) for d in dates]


def heatmap(episodes: list[dict]) -> np.ndarray:
    """7 x 24 counts: weekday (Mon=0) x hour of day."""
    m = np.zeros((7, 24), dtype=int)
    for e in episodes:
        d = datetime.fromtimestamp(e["start_ts"])
        m[d.weekday(), d.hour] += 1
    return m


def by_key(episodes: list[dict], key: str) -> list[tuple[str, int]]:
    c = Counter(e[key] for e in episodes if e.get(key))
    return c.most_common()


def week_comparison(episodes: list[dict], now: datetime | None = None) -> str | None:
    """Encouraging comparison of the last 7 days vs the 7 before. Never a score."""
    now = now or datetime.now()
    end = datetime.combine(now.date() + timedelta(days=1), datetime.min.time()).timestamp()
    wk = 7 * 86400
    this = sum(1 for e in episodes if end - wk <= e["start_ts"] < end)
    last = sum(1 for e in episodes if end - 2 * wk <= e["start_ts"] < end - wk)
    if last == 0:
        return None if this == 0 else "You're building awareness. Every noticed moment counts."
    change = (this - last) / last
    if change <= -0.05:
        return f"{abs(change):.0%} fewer moments than the week before. Nice work noticing."
    if change < 0.05:
        return "About the same as last week. Noticing is the first step."
    return ("A few more moments noticed than last week. Busy weeks happen, and every "
            "noticed moment is practice.")
