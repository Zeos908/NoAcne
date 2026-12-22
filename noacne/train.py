"""Train and evaluate the behavior classifier.

    python -m noacne.train                      # real clips in data/ (+ personal feedback)
    python -m noacne.train --synthetic          # add synthetic clips (bootstrap)
    python -m noacne.train --synthetic-only     # no real data yet: synthetic only
    python -m noacne.train --clip-eval          # also replay held-out clips per fold

Evaluation uses GroupKFold grouped by participant, so nobody appears in both
the training and the test folds. Metrics are reported at the alert threshold,
because what matters is how often an alert would be wrong (precision on the
non-benign classes).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .config import APP_VERSION, Settings, models_dir, project_root
from .detector import CLASSES
from .features import FEATURE_NAMES, FEATURES_VERSION
from .frames import frames_from_npz
from .pipeline import windows_from_frames

LABEL_TO_CLASS = {
    "picking": "picking", "nail_biting": "nail_biting", "hair": "hair",
    "resting_chin": "benign", "scratch": "benign", "glasses": "benign",
    "drinking": "benign", "eating": "benign", "other_near_face": "benign", "none": "benign",
}
POSITIVE = {"picking", "nail_biting", "hair"}
BASE_WINDOWS = "behavior_base_windows.npz"  # cached training windows for personalization


def clip_windows(frames, label: str):
    """Window vectors + class for one clip. For behavior clips, windows where
    the hand is not at the face yet (approach / leaving) are dropped because
    their label is ambiguous."""
    cls = LABEL_TO_CLASS[label]
    X, y = [], []
    for w in windows_from_frames(frames):
        if cls in POSITIVE and w.features["near_frac"] < 0.5:
            continue
        X.append(w.vector)
        y.append(cls)
    return X, y


def _say(msg: str, progress: bool) -> None:
    if progress:
        print(msg, flush=True)


def load_dataset(data_dir: Path | None, synthetic: bool, synth_participants: int = 8,
                 synth_clips: int = 12, seed: int = 0, progress: bool = False):
    from .synth import LABELS
    X, y, groups, clips = [], [], [], []
    n_synth = synth_participants * synth_clips * len(LABELS) if synthetic else 0

    def add(pid, label, frames):
        if label not in LABEL_TO_CLASS:
            return
        xs, ys = clip_windows(frames, label)
        X.extend(xs)
        y.extend(ys)
        groups.extend([pid] * len(xs))
        clips.append((pid, label, frames))
        if progress and len(clips) % 50 == 0:
            total = f"/{n_real + n_synth}" if n_real + n_synth else ""
            print(f"  featurized {len(clips)}{total} clips", flush=True)

    real_paths = []
    if data_dir and data_dir.exists():
        from .replay import find_clips
        real_paths = [(pid, label, path) for pid, label, path in find_clips(data_dir)
                      # data/test/ is the held-out set for tests/test_replay.py
                      if "test" not in path.relative_to(data_dir).parts[:-3]]
    n_real = len(real_paths)
    if n_real:
        _say(f"Loading {n_real} recorded clips from {data_dir} ...", progress)
    for pid, label, path in real_paths:
        frames, _ = frames_from_npz(path)
        add(pid, label, frames)
    if synthetic:
        from .synth import make_dataset
        _say(f"Generating and featurizing {n_synth} synthetic clips (1-3 minutes) ...", progress)
        for pid, label, frames in make_dataset(synth_participants, synth_clips, seed):
            add(pid, label, frames)
    return np.array(X), np.array(y), np.array(groups), clips


def make_model(kind: str = "hgb"):
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    if kind == "rf":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                      class_weight="balanced", n_jobs=-1, random_state=0)
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, max_leaf_nodes=31,
                                          l2_regularization=1.0, class_weight="balanced",
                                          random_state=0)


def decide(proba: np.ndarray, classes: list[str], threshold: float) -> np.ndarray:
    """Alert decision per window: the top non-benign class if it reaches the
    threshold, else benign."""
    out = []
    nb = [i for i, c in enumerate(classes) if c != "benign"]
    for p in proba:
        i = max(nb, key=lambda k: p[k])
        out.append(classes[i] if p[i] >= threshold else "benign")
    return np.array(out)


def report(y_true, y_pred, title: str) -> tuple[str, dict]:
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
    labels = list(CLASSES)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    lines = [f"### {title}", "", "| class | precision | recall | support |", "|---|---|---|---|"]
    for i, c in enumerate(labels):
        lines.append(f"| {c} | {p[i]:.3f} | {r[i]:.3f} | {s[i]} |")
    lines += ["", "Confusion matrix (rows = true, columns = predicted):", "",
              "| true \\ pred | " + " | ".join(labels) + " |", "|---" * (len(labels) + 1) + "|"]
    for i, c in enumerate(labels):
        lines.append(f"| {c} | " + " | ".join(str(v) for v in cm[i]) + " |")
    metrics = {c: {"precision": float(p[i]), "recall": float(r[i]), "support": int(s[i])}
               for i, c in enumerate(labels)}
    return "\n".join(lines), metrics


def cross_validate(X, y, groups, kind: str, threshold: float, weights=None, n_splits=5,
                   progress: bool = False):
    from sklearn.model_selection import GroupKFold
    n_groups = len(set(groups))
    k = min(n_splits, n_groups)
    if k < 2:
        raise SystemExit("Need data from at least 2 participants for grouped CV.")
    gkf = GroupKFold(n_splits=k)
    y_pred = np.empty(len(y), dtype=object)
    folds = []
    for i, (tr, te) in enumerate(gkf.split(X, y, groups), 1):
        _say(f"  fold {i}/{k} ...", progress)
        m = make_model(kind)
        m.fit(X[tr], y[tr], sample_weight=None if weights is None else weights[tr])
        y_pred[te] = decide(m.predict_proba(X[te]), list(m.classes_), threshold)
        folds.append((sorted(set(groups[te])), m))
    return y_pred, folds


def clip_eval(clips, folds, threshold: float) -> str:
    """Replay held-out clips through the full alert pipeline per fold."""
    from .detector import ClassifierScorer
    from .replay import replay_frames
    settings = Settings(mode="bfrb")
    settings.thresholds = {b: threshold for b in settings.thresholds}
    by = defaultdict(lambda: [0, 0])
    for test_groups, model in folds:
        scorer = ClassifierScorer.__new__(ClassifierScorer)
        scorer.model, scorer.feature_names = model, FEATURE_NAMES
        scorer.classes, scorer.name = list(model.classes_), "classifier"
        for pid, label, frames in clips:
            if pid in test_groups:
                r = replay_frames(frames, settings, scorer)
                by[label][0] += 1
                by[label][1] += bool(r.alerts)
    lines = ["### Held-out clip replay (full alert pipeline)", "",
             "| clip label | clips | clips with an alert | should alert? |", "|---|---|---|---|"]
    for label in sorted(by):
        n, a = by[label]
        lines.append(f"| {label} | {n} | {a} ({a / n:.0%}) | {'yes' if label in POSITIVE else 'no'} |")
    return "\n".join(lines)


def personal_samples():
    """Feature vectors from the user's own feedback, if the database exists."""
    try:
        from .storage import Storage
        st = Storage()
        rows = st.feedback_samples()
        st.close()
    except Exception:
        return [], []
    X, y = [], []
    for names, vec, label in rows:
        if label not in CLASSES:
            continue
        d = dict(zip(names, vec))
        if all(n in d for n in FEATURE_NAMES):
            X.append([d[n] for n in FEATURE_NAMES])
            y.append(label)
    return X, y


def fit_and_save(X, y, weights, out: Path, kind: str, meta: dict) -> None:
    import joblib
    model = make_model(kind)
    model.fit(X, y, sample_weight=weights)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    joblib.dump({"model": model, "feature_names": FEATURE_NAMES, "classes": list(model.classes_),
                 "version": APP_VERSION, "meta": meta}, tmp)
    tmp.replace(out)


def retrain_with_feedback(data_dir: Path | None = None, out: Path | None = None,
                          personal_weight: float = 5.0) -> dict:
    """Background personalization: base data + the user's feedback samples."""
    cache = models_dir() / BASE_WINDOWS
    d = np.load(cache, allow_pickle=False) if cache.exists() else None
    if d is not None and "features_version" in d and int(d["features_version"]) == FEATURES_VERSION:
        # saved by `python -m noacne.train`, fast path
        X, y, has_real = d["X"], d["y"].astype(str), bool(d["real"])
    else:  # no cache, or one from an older feature version: rebuild
        data_dir = data_dir or project_root() / "data"
        has_real = data_dir.exists() and any(data_dir.rglob("*.npz"))
        X, y, groups, _ = load_dataset(data_dir if has_real else None, synthetic=not has_real)
    pX, py = personal_samples()
    w = np.ones(len(y))
    if pX:
        X = np.vstack([X, np.array(pX)])
        y = np.concatenate([y, py])
        w = np.concatenate([w, np.full(len(py), personal_weight)])
    if out is None:
        from .detector import personal_model_path
        out = personal_model_path()
    meta = {"trained_at": time.time(), "personal_samples": len(py), "real_data": has_real,
            "n_windows": int(len(y))}
    fit_and_save(X, y, w, out, "hgb", meta)
    return meta


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=project_root() / "data")
    ap.add_argument("--synthetic", action="store_true", help="add synthetic clips")
    ap.add_argument("--synthetic-only", action="store_true", help="ignore data/, synthetic only")
    ap.add_argument("--synth-participants", type=int, default=8)
    ap.add_argument("--synth-clips", type=int, default=12)
    ap.add_argument("--fast", action="store_true",
                    help="skip the evaluation: just train and save the model (much quicker)")
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--personal", action="store_true", help="include your feedback samples (x5)")
    ap.add_argument("--clip-eval", action="store_true", help="replay held-out clips per fold")
    ap.add_argument("--out", type=Path, default=models_dir() / "behavior_clf.joblib")
    ap.add_argument("--report", type=Path, default=None, help="write the results as markdown")
    a = ap.parse_args(argv)

    t0 = time.time()
    data_dir = None if a.synthetic_only else a.data
    use_synth = a.synthetic or a.synthetic_only
    X, y, groups, clips = load_dataset(data_dir, use_synth, a.synth_participants, a.synth_clips,
                                       progress=True)
    if len(y) == 0:
        raise SystemExit(f"No clips found in {a.data}. Record some with `python -m noacne.collect`, "
                         "or run with --synthetic-only to bootstrap.")
    real = sorted({g for g in groups if not g.startswith("synth")})
    print(f"{len(y)} windows from {len(clips)} clips, {len(set(groups))} participants "
          f"({len(real)} real) in {time.time() - t0:.0f}s")
    print("windows per class:", dict(Counter(y)))

    weights = np.ones(len(y))
    if a.personal:
        pX, py = personal_samples()
        if pX:
            X = np.vstack([X, np.array(pX)])
            y = np.concatenate([y, py])
            groups = np.concatenate([groups, ["personal"] * len(py)])
            weights = np.concatenate([weights, np.full(len(py), 5.0)])
            print(f"+ {len(py)} personal feedback samples (weight x5)")

    source = "synthetic data only" if not real else (
        f"{len(real)} real participants" + (" + synthetic" if use_synth else ""))
    sections = [f"## Classifier results ({source})", "",
                f"GroupKFold by participant, {min(5, len(set(groups)))} folds. "
                f"Window = 2 s, stride 0.5 s. Decision: top non-benign class if its probability "
                f">= {a.threshold}, else benign.", ""]
    if not real:
        sections += ["> **These numbers come from synthetic landmark data.** They show the pipeline "
                     "works end to end, not how well it works on real people. Replace them with "
                     "results from real clips before citing them.", ""]
    runs = [] if a.fast else [("rf", "RandomForest baseline"), ("hgb", "HistGradientBoosting (shipped)")]
    if a.fast:
        print("--fast: skipping the cross-validated evaluation.")
    for kind, name in runs:
        print(f"Evaluating {name} (grouped 5-fold cross-validation) ...", flush=True)
        y_pred, folds = cross_validate(X, y, groups, kind, a.threshold, weights, progress=True)
        text, _ = report(y, y_pred, name)
        sections += [text, ""]
        print(text, "\n")
        if kind == "hgb" and a.clip_eval:
            print("Replaying held-out clips ...", flush=True)
            ce = clip_eval(clips, folds, a.threshold)
            sections += [ce, ""]
            print(ce, "\n")

    base = ~np.isin(groups, ["personal"])
    np.savez_compressed(a.out.parent / BASE_WINDOWS, X=X[base], y=y[base].astype(str),
                        real=np.array(bool(real)), features_version=np.array(FEATURES_VERSION))
    meta = {"trained_at": time.time(), "source": source, "n_windows": int(len(y)),
            "participants": len(set(groups)), "threshold": a.threshold}
    print("Training the final model on all data ...", flush=True)
    fit_and_save(X, y, weights, a.out, "hgb", meta)
    print(f"saved {a.out}  ({time.time() - t0:.0f}s total)")
    if a.report and not a.fast:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text("\n".join(sections), encoding="utf-8")
        print(f"wrote {a.report}")
    (a.out.with_suffix(".json")).write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
