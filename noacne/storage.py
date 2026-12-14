"""SQLite storage: episodes, feedback samples, monitoring sessions.

Only event metadata is stored. Never images or video.
"""
from __future__ import annotations

import csv
import json
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np

from .config import data_dir

SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes (
  id INTEGER PRIMARY KEY,
  start_ts REAL NOT NULL,
  end_ts REAL NOT NULL,
  behavior TEXT NOT NULL,        -- picking | nail_biting | hair | face_touch
  region TEXT,
  peak_conf REAL,
  alerted INTEGER NOT NULL,      -- 0/1
  feedback TEXT,                 -- NULL | false_alarm | confirmed
  active_app TEXT,               -- NULL unless user opted in
  alert_ts REAL                  -- when the first alert fired (NULL if none)
);
CREATE INDEX IF NOT EXISTS episodes_start ON episodes(start_ts);

CREATE TABLE IF NOT EXISTS feedback_samples (  -- for personalization
  id INTEGER PRIMARY KEY,
  ts REAL NOT NULL,
  features BLOB NOT NULL,        -- serialized feature vector (JSON: names + values)
  label TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (           -- time the app was actively monitoring
  id INTEGER PRIMARY KEY,
  start_ts REAL NOT NULL,
  end_ts REAL
);
"""

EPISODE_COLUMNS = ("id", "start_ts", "end_ts", "behavior", "region", "peak_conf",
                   "alerted", "feedback", "active_app", "alert_ts")


def default_db_path() -> Path:
    return data_dir() / "noacne.sqlite"


def sample_db_path() -> Path:
    """Separate database for the demo's sample week, never mixed with real data."""
    return data_dir() / "sample_data.sqlite"


class Storage:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else default_db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        with self._lock:
            self.conn.executescript(SCHEMA)
            self.conn.commit()

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    # ---------------------------------------------------------------- episodes
    def add_episode(self, start_ts, end_ts, behavior, region=None, peak_conf=None,
                    alerted=False, feedback=None, active_app=None, alert_ts=None) -> int:
        with self._lock:
            cur = self.conn.execute(
                "INSERT INTO episodes (start_ts, end_ts, behavior, region, peak_conf, alerted,"
                " feedback, active_app, alert_ts) VALUES (?,?,?,?,?,?,?,?,?)",
                (float(start_ts), float(end_ts), behavior, region,
                 None if peak_conf is None else float(peak_conf), int(bool(alerted)),
                 feedback, active_app, alert_ts))
            self.conn.commit()
            return int(cur.lastrowid)

    def save_episode(self, ep) -> int:
        """Persist a detector.Episode (insert once, then update)."""
        if ep.db_id is None:
            ep.db_id = self.add_episode(ep.start_ts, ep.end_ts, ep.behavior, ep.region,
                                        ep.peak_conf, ep.alerted, ep.feedback, ep.active_app,
                                        ep.alert_ts)
        else:
            self.set_feedback(ep.db_id, ep.feedback)
        return ep.db_id

    def set_feedback(self, episode_id: int, feedback: str | None) -> None:
        with self._lock:
            self.conn.execute("UPDATE episodes SET feedback=? WHERE id=?", (feedback, episode_id))
            self.conn.commit()

    def episodes(self, since: float | None = None, until: float | None = None) -> list[dict]:
        q, args = "SELECT * FROM episodes WHERE 1=1", []
        if since is not None:
            q += " AND start_ts >= ?"
            args.append(since)
        if until is not None:
            q += " AND start_ts < ?"
            args.append(until)
        with self._lock:
            rows = self.conn.execute(q + " ORDER BY start_ts", args).fetchall()
        return [dict(r) for r in rows]

    def export_csv(self, path: str | Path) -> int:
        rows = self.episodes()
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["start", "end", "duration_s", "behavior", "region", "peak_confidence",
                        "alerted", "feedback", "active_app"])
            for r in rows:
                w.writerow([
                    time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r["start_ts"])),
                    time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r["end_ts"])),
                    round(r["end_ts"] - r["start_ts"], 1), r["behavior"], r["region"] or "",
                    "" if r["peak_conf"] is None else round(r["peak_conf"], 2),
                    "yes" if r["alerted"] else "no", r["feedback"] or "", r["active_app"] or "",
                ])
        return len(rows)

    # ---------------------------------------------------------------- feedback
    def add_feedback_sample(self, names: list[str], vector, label: str, ts: float | None = None) -> None:
        blob = json.dumps({"names": list(names), "values": [float(v) for v in np.asarray(vector)]})
        with self._lock:
            self.conn.execute("INSERT INTO feedback_samples (ts, features, label) VALUES (?,?,?)",
                              (ts or time.time(), blob.encode("utf-8"), label))
            self.conn.commit()

    def feedback_samples(self) -> list[tuple[list[str], list[float], str]]:
        with self._lock:
            rows = self.conn.execute("SELECT features, label FROM feedback_samples").fetchall()
        out = []
        for r in rows:
            d = json.loads(bytes(r["features"]).decode("utf-8"))
            out.append((d["names"], d["values"], r["label"]))
        return out

    def feedback_count(self) -> int:
        with self._lock:
            return int(self.conn.execute("SELECT COUNT(*) FROM feedback_samples").fetchone()[0])

    # ---------------------------------------------------------------- sessions
    def start_session(self, ts: float | None = None) -> int:
        with self._lock:
            cur = self.conn.execute("INSERT INTO sessions (start_ts) VALUES (?)", (ts or time.time(),))
            self.conn.commit()
            return int(cur.lastrowid)

    def end_session(self, sid: int, ts: float | None = None) -> None:
        with self._lock:
            self.conn.execute("UPDATE sessions SET end_ts=? WHERE id=?", (ts or time.time(), sid))
            self.conn.commit()

    def monitored_seconds(self, since: float, until: float | None = None) -> float:
        until = until or time.time()
        with self._lock:
            rows = self.conn.execute(
                "SELECT start_ts, COALESCE(end_ts, ?) AS e FROM sessions WHERE COALESCE(end_ts, ?) > ?",
                (until, until, since)).fetchall()
        return sum(max(0.0, min(r["e"], until) - max(r["start_ts"], since)) for r in rows)

    # ------------------------------------------------------------------ delete
    def delete_all(self) -> None:
        with self._lock:
            self.conn.executescript("DELETE FROM episodes; DELETE FROM feedback_samples;"
                                    " DELETE FROM sessions;")
            self.conn.commit()
            self.conn.execute("VACUUM")
