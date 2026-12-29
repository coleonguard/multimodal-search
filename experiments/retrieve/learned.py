"""Train a transferable interval scorer on out-of-person one-second relevance curves."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from experiments.bounds import data, language
from experiments.refine import corpus

from . import assets, bridge, rank
from .panel import OUT


def crossfit():
    rows, y, words = bridge.read_fold(2, language.annotations(False))
    iv = assets.load()
    people = np.array([r[1] for r in rows])
    keys = np.array([corpus.phrase(r[2]) for r in rows])
    duration = np.array([len(iv[r[0]]) for r in rows])
    sim = np.zeros((len(rows), max(duration)), np.float32)
    prior = np.zeros((len(rows), 33))
    taken = np.zeros(len(rows), int)
    audit = []
    for train, test in GroupKFold(5).split(y, groups=people):
        blocked = set(keys[test])
        fit = np.array([i for i in train if keys[i] not in blocked])
        if set(people[fit]) & set(people[test]):
            raise ValueError("Crossfit leakage")
        model = bridge.learn([rows[i] for i in fit], y[fit], words[fit], iv)
        q, prior[test] = bridge.project(model, words[test])
        for i, w in zip(test, q, strict=True):
            sim[i, : duration[i]] = bridge.unit(iv[rows[i][0]]) @ w
        taken[test] += 1
        audit.append(
            {"fit": len(fit), "held": len(test), "dropped": len(train) - len(fit)}
        )
    if not np.all(taken == 1):
        raise ValueError("Crossfit coverage")
    data.write(OUT / "folds.json", audit)
    np.savez(OUT / "training.npz", duration=duration, sim=sim, prior=prior, y=y)
    print("completed", audit)


def design(signal, step, duration, prior):
    spans, mean, out, pos, width, dist = rank.terms(signal, step, duration, prior)
    a, b = spans.T
    t = (a + b) / 2
    x = rank.standard(signal.astype(float))
    centers = (np.arange(len(x)) + 0.5) * step
    prob = np.interp(t / duration, (np.arange(32) + 0.5) / 32, prior[:32])
    peak = centers[x.argmax()]

    def at(times):
        return np.interp(times, centers, x)

    columns = np.column_stack(
        [
            mean,
            out,
            mean - out,
            pos,
            prob,
            width,
            dist,
            np.abs(dist),
            t / duration,
            a,
            duration - b,
            t - peak,
            np.abs(t - peak),
            at(t),
            at(a + 0.5),
            at(b - 0.5),
            at(a - 1.5),
            at(b + 1.5),
            at(a + 0.5) - at(a - 1.5),
            at(b - 0.5) - at(b + 1.5),
            np.full(len(t), duration),
            np.full(len(t), prior[-1]),
        ]
    )
    return spans, columns.astype("f")


def target(spans, y):
    a, b = spans.T
    lo, hi = y
    t = (a + b) / 2
    hit = (lo <= t) & (t < hi)
    iou = np.maximum(0, np.minimum(b, hi) - np.maximum(a, lo)) / (
        np.maximum(b, hi) - np.minimum(a, lo)
    )
    error = np.abs(spans - y)
    # Unit reward for a midpoint hit with credit for overlap and a cost for distant cuts.
    return (
        hit.astype(float)
        + 0.5 * iou
        + 0.15 * (error.max(1) <= 1)
        - 0.04 * error.mean(1)
        - 0.25 * (error.max(1) > 15)
    )


def fit():
    with np.load(OUT / "training.npz") as z:
        sims, durations, priors, y = [z[k] for k in ["sim", "duration", "prior", "y"]]
    xs, ys = [], []
    for s, d, p, ref in zip(sims, durations, priors, y, strict=True):
        spans, x = design(s[:d], 1, d, p)
        # A constant number of examples per query prevents longer clips dominating the fit.
        idx = np.linspace(0, len(x) - 1, min(48, len(x))).round().astype(int)
        xs.append(x[idx])
        ys.append(target(spans[idx], ref))
    return HistGradientBoostingRegressor(
        max_iter=90,
        max_leaf_nodes=15,
        min_samples_leaf=150,
        learning_rate=0.08,
        l2_regularization=3.0,
        random_state=41,
        early_stopping=False,
    ).fit(np.vstack(xs), np.concatenate(ys))


def rerank(model, signals):
    items = [design(*s) for s in signals]
    values = model.predict(np.concatenate([columns for _, columns in items]))
    offsets = np.cumsum([0] + [len(s) for s, _ in items])
    return np.stack(
        [
            rank.top(spans, values[offsets[i] : offsets[i + 1]], rank.GAP)
            for i, (spans, _) in enumerate(items)
        ]
    )


if __name__ == "__main__":
    crossfit()
