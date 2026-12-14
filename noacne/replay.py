"""Replay recorded (or synthetic) landmark clips through the full detector.

    python -m noacne.replay data/                    # every clip under data/
    python -m noacne.replay data/p01/picking/x.npz   # one clip
    python -m noacne.replay --synthetic              # synthetic clips, per label
    python -m noacne.replay --demo                   # the rehearsed demo sequence
    python -m noacne.replay data/ --heuristic        # ignore the trained model

Prints, per clip label, how often an alert fired. Useful for tuning
thresholds without a camera, and used by the regression tests.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .config import Settings, Tuning
from .detector import Event, load_scorer
from .frames import FrameData, frames_from_npz
from .pipeline import Pipeline

POSITIVE = {"picking", "nail_biting", "hair"}


@dataclass
class ReplayResult:
    events: list[Event]
    alerts: list[Event]
    episodes: list[Event]
    max_scores: dict[str, float]


def replay_frames(frames: list[FrameData], settings: Settings | None = None,
                  scorer=None, tuning: Tuning | None = None) -> ReplayResult:
    settings = settings or Settings()
    pipe = Pipeline(settings, tuning, scorer)
    events: list[Event] = []
    max_scores: dict[str, float] = defaultdict(float)
    for fr in frames:
        out = pipe.process(fr)
        events += out.events
        for k, v in (out.scores or {}).items():
            max_scores[k] = max(max_scores[k], v)
    events += pipe.reset()
    return ReplayResult(
        events, [e for e in events if e.kind == "alert"],
        [e for e in events if e.kind == "episode_end"], dict(max_scores))


def find_clips(root: Path) -> list[tuple[str, str, Path]]:
    """(participant, label, path) for data/<participant>/<label>/<clip>.npz."""
    if root.is_file():
        return [(root.parent.parent.name, root.parent.name, root)]
    return [(p.parent.parent.name, p.parent.name, p) for p in sorted(root.rglob("*.npz"))]


def summarize(rows: list[tuple[str, ReplayResult]], mode: str = "bfrb") -> str:
    by = defaultdict(lambda: [0, 0])
    for label, r in rows:
        by[label][0] += 1
        by[label][1] += bool(r.alerts)
    lines = [f"{'label':18s} clips  alerted", "-" * 34]
    for label in sorted(by):
        n, a = by[label]
        should = POSITIVE | ({"resting_chin", "scratch", "other_near_face", "nail_biting", "hair",
                              "picking"} if mode != "bfrb" else set())
        tag = "  <- should alert" if label in should else ""
        lines.append(f"{label:18s} {n:5d}  {a:4d} ({a / n:4.0%}){tag}")
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", nargs="?", type=Path)
    ap.add_argument("--synthetic", action="store_true", help="replay synthetic clips")
    ap.add_argument("--demo", action="store_true", help="replay the demo sequence")
    ap.add_argument("--heuristic", action="store_true", help="force the heuristic scorer")
    ap.add_argument("--mode", default="bfrb", choices=["bfrb", "skin", "both"])
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)

    settings = Settings(mode=a.mode)
    scorer = load_scorer(not a.heuristic)
    print(f"scorer: {scorer.name}")
    rows = []
    if a.demo:
        from .synth import demo_sequence
        for label, frames in demo_sequence(a.seed):
            r = replay_frames(frames, settings, scorer)
            print(f"{label:14s} {frames[-1].ts:5.1f}s  alerts={len(r.alerts)}  "
                  f"max scores={ {k: round(v, 2) for k, v in r.max_scores.items()} }")
        return
    if a.synthetic:
        from .synth import make_dataset
        for pid, label, frames in make_dataset(4, 6, seed=a.seed):
            rows.append((label, replay_frames(frames, settings, scorer)))
    elif a.path:
        for pid, label, path in find_clips(a.path):
            frames, _ = frames_from_npz(path)
            r = replay_frames(frames, settings, scorer)
            rows.append((label, r))
            if a.verbose:
                print(f"{path}: alerts={[(round(e.ts - frames[0].ts, 1), e.behavior) for e in r.alerts]}")
    else:
        ap.error("give a path, --synthetic or --demo")
    print(summarize(rows, a.mode))


if __name__ == "__main__":
    main()
