"""Train Multi on timed actions. No research scores, text mappings or weights enter the fit."""

import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

from prod.ranking import Ranker, features

from . import data

OUT = Path("runs/commercial")
FIT, VALID, TEST = range(29, 55), range(16, 29), range(3, 16)
FPS = 4


def write(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def unit(x):
    return x / np.linalg.norm(x)


def person(name):
    return int(name[1:3])


def prototypes(clips):
    """One action direction per training person, using foreground minus clip mean."""
    grouped = defaultdict(list)
    for name, (frames, _, segments) in clips.items():
        author = person(name)
        if author not in FIT:
            raise ValueError("Non-training person in prototype fit")
        t = np.arange(len(frames)) / FPS
        background = frames.mean(0)
        for label, a, b in segments:
            selected = frames[(a <= t) & (t < b)]
            if len(selected):
                delta = selected.mean(0) - background
                if np.linalg.norm(delta) > 1e-7:
                    grouped[author, label].append(unit(delta))
    by_label = defaultdict(dict)
    for (author, label), values in grouped.items():
        by_label[label][author] = np.mean(values, axis=0)
    return by_label


def queries(clips, bank):
    """Omit ambiguous repeated labels and never query with features from the same person."""
    for name, (frames, duration, segments) in clips.items():
        counts = Counter(label for label, _, _ in segments)
        for label, a, b in segments:
            if counts[label] != 1:
                continue
            others = [v for p, v in bank.get(label, {}).items() if p != person(name)]
            if others:
                yield name, frames, duration, unit(np.mean(others, axis=0)), (a, b)


def iou(a, b, ref):
    lo, hi = ref
    return np.maximum(0, np.minimum(b, hi) - np.maximum(a, lo)) / (
        np.maximum(b, hi) - np.minimum(a, lo)
    )


def examples(clips, bank):
    for _, frames, _, query, ref in queries(clips, bank):
        a, b, *terms = features(frames @ query, FPS)
        yield terms, iou(a / FPS, b / FPS, ref)


def fit(ex, center, alpha, ridge):
    """Nonnegative ridge on within-query differences, equal weight per query."""
    gram = np.zeros((3, 3))
    rhs = np.zeros(3)
    for (mean, flank, seconds), y in ex:
        ratio = seconds / center
        scale = ratio**alpha
        x = np.column_stack(
            (mean * scale, (mean - flank) * scale, -np.abs(np.log(ratio)))
        )
        # Centering gives all pairwise differences without building quadratic matrices.
        x -= x.mean(axis=0)
        gram += x.T @ x / len(x)
        rhs += x.T @ (y - y.mean()) / len(x)
    # Solve from sufficient statistics. Normalize the mean coefficient to one.
    lower = np.linalg.cholesky(gram / len(ex) + ridge * np.eye(3))
    (base, context, duration), _ = nnls(lower.T, np.linalg.solve(lower, rhs / len(ex)))
    weight = base + context
    if weight <= 1e-10:
        raise ValueError("No visual signal in training data")
    return Ranker(
        "multi-breakfast-fineart-v1",
        "commercial",
        center,
        alpha,
        round(float(context / weight), 8),
        round(float(duration / weight), 8),
    )


def summary(clips, examples):
    return {
        "people": len({person(k) for k in clips}),
        "recordings": len(clips),
        "actions": sum(len(segments) for _, _, segments in clips.values()),
        "queries": len(examples),
    }


def train():
    OUT.mkdir(exist_ok=True, parents=True)
    episodes, robot = data.fineart()
    clips, dropped = data.breakfast([*FIT, *VALID])
    train = {k: v for k, v in clips.items() if person(k) in FIT}
    dev = {k: v for k, v in clips.items() if person(k) in VALID}
    actions = [b - a for _, _, segments in train.values() for _, a, b in segments]
    center = round(float(np.sqrt(np.median(robot) * np.median(actions))), 6)
    bank = prototypes(train)
    fit_set = list(examples(train, bank))
    dev_set = list(examples(dev, bank))
    trials = []
    for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
        for ridge in [0.001, 0.03, 0.3]:
            model = fit(fit_set, center, alpha, ridge)
            score = np.mean([y[np.argmax(model.score(*x))] for x, y in dev_set])
            trials.append(
                {
                    "ridge": ridge,
                    "validation_iou": round(float(score), 8),
                    "ranker": asdict(model),
                }
            )
    best = max(trials, key=lambda x: x["validation_iou"])
    write(OUT / "multi.json", best["ranker"])
    # Only an evaluation aid. Worker deployments do not need action prototypes.
    np.savez(
        OUT / "queries.npz",
        **{k: np.mean(list(v.values()), axis=0) for k, v in bank.items()},
    )
    report = {
        "train": summary(train, fit_set),
        "validation": summary(dev, dev_set),
        "excluded": dropped,
        "fineart": {"episodes": episodes, "subtasks": len(robot)},
        "median_seconds": {
            "breakfast": round(float(np.median(actions)), 6),
            "fineart": round(float(np.median(robot)), 6),
        },
        "sha256": data.digest(OUT / "multi.json"),
        "queries_sha256": data.digest(OUT / "queries.npz"),
        "selected": best,
        "trials": trials,
    }
    write(OUT / "fit.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "trials"}, indent=2))


if __name__ == "__main__":
    train()
