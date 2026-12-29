"""Out-of-fold repeated-action stress test. Only visual features enter each detector."""

import json
import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import HistGradientBoostingClassifier

from .data import OUT, SPECS, digest, write

METHODS = ("Raw", "Smooth", "Switch", "Gated", "Snap")
PENALTIES = (0.05, 0.12, 0.25, 0.5, 1, 2, 4, 8)
GRIDS = {
    "Raw": [0],
    "Smooth": [0.2, 0.4, 0.8, 1.6, 3.2],
    "Switch": list(PENALTIES),
    "Gated": list(PENALTIES),
    "Snap": list(product(PENALTIES, (0.4, 1.2))),
}


def runs(y):
    boundaries = np.r_[0, np.flatnonzero(y[1:] != y[:-1]) + 1, len(y)]
    return np.column_stack((y[boundaries[:-1]], boundaries[:-1], boundaries[1:]))


def features(x):
    # Differences of mean visual vectors on the left and right of each transition.
    t = np.arange(1, len(x))
    c = np.empty((len(x) + 1, x.shape[1]), np.float32)
    c[0] = 0
    np.cumsum(x, axis=0, out=c[1:])
    out = []
    for k in (1, 2, 4, 8, 16, 32):
        l, r = np.maximum(t - k, 0), np.minimum(t + k, len(x))
        z = (c[t] - c[l]) / (t - l).astype(np.float32)[:, None]
        z -= (c[r] - c[t]) / (r - t).astype(np.float32)[:, None]
        out.append(np.linalg.norm(z, axis=1))
    return np.stack(out, axis=1)


def ridge_sums(x, y, n):
    # A shared visual classifier gives all decoders exactly the same frame scores.
    gram = x.T @ x
    xy = np.stack([x[y == k].sum(0) for k in range(n)], axis=1)
    return gram, xy


def detectors(ds):
    fps, folds, n = SPECS[ds]
    step = fps // 5
    folder = OUT / ds
    rows = json.loads((folder / "manifest.json").read_text())
    classes = n + (2 if ds == "50salads" else 1)
    moments = []
    cache = []
    for f in range(folds):
        group = []
        for r in rows:
            if r["fold"] != f:
                continue
            with np.load(folder / (r["vid"] + ".npz")) as d:
                x, y = d["x"], d["y"]
            centers = np.minimum(len(y) - 1, step // 2 + step * np.arange(len(x)))
            target = y[centers]
            group.append((r["vid"], x, target, features(x)))
        xx = np.concatenate([g[1] for g in group])
        yy = np.concatenate([g[2] for g in group])
        moments.append(ridge_sums(xx, yy, classes))
        cache.append(group)
        print(ds, "prepared", f, flush=True)
    for test in range(folds):
        cal = (test + 1) % folds
        fit = sorted(set(range(folds)) - {test, cal})
        gram = sum(moments[j][0] for j in fit)
        xy = sum(moments[j][1] for j in fit)
        gram.flat[:: len(gram) + 1] += np.trace(gram) / len(gram)
        weights = np.linalg.solve(gram, xy)
        train = [g for j in fit for g in cache[j]]
        bx = np.concatenate([g[3] for g in train])
        by = np.concatenate([g[2][1:] != g[2][:-1] for g in train])
        model = HistGradientBoostingClassifier(
            max_iter=55,
            max_leaf_nodes=9,
            min_samples_leaf=35,
            l2_regularization=1,
            early_stopping=False,
            random_state=7,
        ).fit(bx, by)
        scores = {}
        for j in (test, cal):
            for vid, x, _, z in cache[j]:
                scores["s" + vid] = x @ weights
                p = model.predict_proba(z)[:, 1]
                scores["b" + vid] = p / (p + 3 * by.mean())
        np.savez(folder / f"fold{test}.npz", **scores)
        print(ds, "held out", test, "calibration", cal, "fit", fit, flush=True)


def decode(scores, cost):
    """Exact best path with a frame-dependent cost for changing action."""
    values = scores[0].copy()
    best = np.empty(len(scores) - 1, np.int16)
    change = np.empty((len(scores) - 1, scores.shape[1]), bool)
    for i, row in enumerate(scores[1:]):
        j = int(values.argmax())
        best[i] = j
        alt = values[j] - cost[i]
        change[i] = values < alt
        np.maximum(values, alt, out=values)
        values += row
    path = np.empty(len(scores), np.int16)
    path[-1] = values.argmax()
    for i in range(len(scores) - 2, -1, -1):
        j = path[i + 1]
        path[i] = best[i] if change[i, j] else j
    return path


def snap(intervals, boundary, radius):
    # Midpoints keep adjacent transitions ordered even for very short runs.
    original = intervals[:, 1].copy()
    edges = np.r_[original, intervals[-1, 2]]
    for j, t in enumerate(original[1:], 1):
        lo = max((edges[j - 1] + t) // 2 + 1, t - radius)
        hi = min((t + edges[j + 1] - 1) // 2, t + radius)
        choices = np.arange(lo, hi + 1)
        new = int(
            choices[(boundary[choices - 1] - 0.08 * np.abs(choices - t)).argmax()]
        )
        intervals[j - 1, 2] = intervals[j, 1] = new
    return intervals


def proposals(s, b, method, param, cache):
    if method == "Raw":
        return runs(s.argmax(1))
    if method == "Smooth":
        return runs(gaussian_filter1d(s, param * 5, axis=0, mode="nearest").argmax(1))
    penalty = param[0] if method == "Snap" else param
    key = (method != "Switch", penalty)
    if key not in cache:
        cost = penalty * (1 - 0.90 * b) if key[0] else np.full(len(b), penalty)
        cache[key] = runs(decode(s, cost))
    intervals = cache[key]
    return (
        snap(intervals.copy(), b, round(5 * param[1]))
        if method == "Snap"
        else intervals
    )


@dataclass
class Sample:
    actor: str
    vid: str
    fps: int
    length: int
    gold: np.ndarray
    s: np.ndarray
    b: np.ndarray
    cache: dict


def samples(ds, fold, stage):
    folder = OUT / ds
    fps, k, n = SPECS[ds]
    rows = json.loads((folder / "manifest.json").read_text())
    group = (fold + 1) % k if stage == "cal" else fold
    with np.load(folder / f"fold{fold}.npz") as z:
        for r in rows:
            if r["fold"] == group:
                vid = r["vid"]
                with np.load(folder / (vid + ".npz")) as raw:
                    gold = runs(raw["y"])
                yield Sample(
                    ds + "-" + r["actor"],
                    vid,
                    fps,
                    r["frames"],
                    gold[gold[:, 0] < n],
                    z["s" + vid],
                    z["b" + vid],
                    {},
                )


def predict(item, ds, method, config):
    out = proposals(item.s, item.b, method, config, item.cache)
    kept = out[out[:, 0] < SPECS[ds][2]].copy()
    kept[:, 1:] = np.minimum(item.length, kept[:, 1:] * (item.fps // 5))
    return kept


def match(p, g, fps):
    """Half-open intervals with class ID in column 0. Preserve native reference frames."""
    a, b = p[:, 1, None], p[:, 2, None]
    l, r = g[:, 1], g[:, 2]
    overlap = np.maximum(0, np.minimum(b, r) - np.maximum(a, l)) * (
        p[:, 0, None] == g[:, 0]
    )
    matrix = overlap / ((b - a) + (r - l) - overlap)
    links = 2 * overlap >= np.minimum(b - a, r - l)
    i, j = linear_sum_assignment(np.where(matrix >= 0.5, matrix, 0.0), maximize=True)
    good = matrix[i, j] >= 0.5
    i, j = i[good], j[good]
    errors = np.abs(p[i, 1:] - g[j, 1:]) * 1000 / fps
    counts = np.array(
        [
            len(g),
            len(p),
            len(j),
            np.sum(np.all(errors <= 500, axis=1)),
            np.sum(links.sum(0) > 1),
            np.sum(links.sum(1) > 1),
        ]
    )
    return counts, dict(zip(j.tolist(), errors, strict=True))


def tune(ds):
    frozen = []
    for fold in range(SPECS[ds][1]):
        calibration = list(samples(ds, fold, "cal"))
        params = {}
        for m in METHODS:

            def utility(v, calibration=calibration, m=m):
                g, p, tp, close, splits, merges = sum(
                    match(predict(d, ds, m, v), d.gold, d.fps)[0] for d in calibration
                )
                return ((tp + close) / (g + p), -splits - merges)

            params[m] = max(GRIDS[m], key=utility)
        print(ds, fold, params, flush=True)
        frozen.append(params)
    write(OUT / ds / "settings.json", {"folds": frozen, "code": digest(Path(__file__))})


if __name__ == "__main__":
    ds = sys.argv[1]
    detectors(ds)
    tune(ds)
