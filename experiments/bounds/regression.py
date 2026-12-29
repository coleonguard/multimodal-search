"""Fit interval estimators, choose settings on calibration actors, freeze predictions."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from .data import HERE, OUT, checked, digest, write


def project(pred, duration):
    # Half-open intervals must lie in the available visual timeline.
    left = np.clip(pred[:, 0], 0, duration - 0.5)
    right = np.clip(pred[:, 1], left + 0.5, duration)
    return np.column_stack((left, right))


def fit(x, y, eval_x, loss):
    estimators = [
        HistGradientBoostingRegressor(
            loss=loss,
            max_iter=85,
            max_leaf_nodes=13,
            min_samples_leaf=45,
            l2_regularization=2.0,
            learning_rate=0.075,
            early_stopping=False,
            random_state=31,
        ).fit(x, end)
        for end in y.T
    ]
    return np.column_stack([model.predict(eval_x) for model in estimators])


def scores(y, p):
    # Each request always returns one candidate. Charge both errors even on the wrong event.
    overlap = np.maximum(0, np.minimum(y[:, 1], p[:, 1]) - np.maximum(y[:, 0], p[:, 0]))
    union = np.maximum(y[:, 1], p[:, 1]) - np.minimum(y[:, 0], p[:, 0])
    iou = overlap / union
    point = p.mean(1)
    err = np.abs(y - p) * 1000
    return np.column_stack(
        (
            (y[:, 0] <= point) & (point < y[:, 1]),
            iou >= 0.5,
            iou >= 0.7,
            err[:, 0],
            err[:, 1],
            err.max(1) <= 500,
            err.max(1) <= 1000,
        )
    )


def metric(v):
    e = v[:, 3:5]
    return {
        "n": len(v),
        "center": round(100 * v[:, 0].mean(), 2),
        "iou50": round(100 * v[:, 1].mean(), 2),
        "iou70": round(100 * v[:, 2].mean(), 2),
        "mean_ms": round(float(e.mean()), 1),
        "p95_ms": round(float(np.percentile(e, 95)), 1),
        "mean_start": round(e[:, 0].mean(), 1),
        "mean_end": round(e[:, 1].mean(), 1),
        "p95_start": round(float(np.percentile(e[:, 0], 95)), 1),
        "p95_end": round(float(np.percentile(e[:, 1], 95)), 1),
        "both500": round(100 * v[:, 5].mean(), 2),
        "both1000": round(100 * v[:, 6].mean(), 2),
    }


def query_prior(qids, groups, y, duration):
    """Project text into timing priors using separate people for each training fold."""
    embeddings = np.empty((12404, 512), np.float32)
    for part in ("train", "validation"):
        with np.load(checked(part + ".npz")) as d:
            embeddings[d["qid"]] = d["text"]
    words = embeddings[qids].astype(float)
    relative = y / duration[:, None]
    t = (np.arange(8) + 0.5) / 8
    target = np.column_stack(
        (
            relative,
            np.log(y[:, 1] - y[:, 0]),
            (relative[:, 0, None] <= t) & (relative[:, 1, None] > t),
        )
    )
    result = np.empty((len(words), target.shape[1]))
    folds = list(GroupKFold(5).split(y, groups=groups))
    folds.append((np.arange(len(y)), np.arange(len(y), len(words))))
    for tr, va in folds:
        w = words[tr]
        a = target[tr]
        beta = np.linalg.solve(w.T @ w + np.eye(w.shape[1]), w.T @ (a - a.mean(0)))
        result[va] = words[va] @ beta + a.mean(0)
    return result


def main():
    with (
        np.load(OUT / "char2.npz") as train,
        np.load(OUT / "char1.npz") as cal,
        np.load(OUT / "char0.npz") as test,
    ):
        # The holdout target array is never accessed in this script.
        x, y = train["x"], train["y"]
        f = np.vstack([cal["x"], test["x"]])
        base = np.vstack([cal["p"], test["p"]])
        yc = cal["y"]
        priors = query_prior(
            np.r_[train["ids"], cal["ids"], test["ids"]], train["who"], y, x[:, 0]
        )
        if any(
            set(a["who"]) & set(b["who"])
            for a, b in ((train, cal), (cal, test), (train, test))
        ):
            raise ValueError("Participant overlap")
    duration = f[:, 0]
    candidates = {"5s": base[:, :2], "M2": base[:, 2:4], "Visual": base[:, 4:]}
    # A strong duration-only control captures start/end bias without looking at visual data.
    candidates["Clock"] = project(fit(x[:, :1], y, f[:, :1], "squared_error"), duration)
    m = base[:, 2:4]
    median = np.median(y[:, 1] - y[:, 0])
    prior = project(m.mean(1)[:, None] + np.array([-median / 2, median / 2]), duration)
    candidates["Duration"] = 0.5 * (m + prior)
    candidates["Median"] = project(fit(x, y, f, "absolute_error"), duration)
    candidates["Mean"] = project(fit(x, y, f, "squared_error"), duration)
    candidates["Residual"] = project(
        m + fit(x, y - x[:, 1:3], f, "squared_error"), duration
    )
    anchor = base[:, :2].mean(1)
    fixed = project(anchor[:, None] + np.array([-median / 2, median / 2]), duration)
    candidates["Anchor"] = fixed
    px = np.column_stack([x, priors[: len(x)]])
    pf = np.column_stack([f, priors[len(x) :]])
    candidates["Query"] = project(fit(px, y, pf, "absolute_error"), duration)
    candidates["Blend"] = 0.5 * (candidates["Query"] + fixed)
    # Cap movement relative to the ranked hit. Large corrections risk a different event.
    correction = candidates["Query"] - fixed
    candidates["Local"] = project(fixed + np.clip(correction, -2, 2), duration)
    check = {k: metric(scores(yc, p[: len(yc)])) for k, p in candidates.items()}
    eligible = [
        k
        for k, v in check.items()
        if k not in ("5s", "Clock")
        and v["iou50"] >= check["M2"]["iou50"] - 2
        and v["center"] >= check["M2"]["center"] - 2
    ]
    pick = min(eligible, key=lambda k: check[k]["mean_ms"] + 0.25 * check[k]["p95_ms"])
    # Secondary option for workflows where missing a moment is costlier.
    guarded = [k for k in eligible if check[k]["center"] >= check["5s"]["center"] - 2]
    detect = max(guarded, key=lambda k: check[k]["iou50"]) if guarded else None
    np.savez(OUT / "estimates.npz", **{k: p[len(yc) :] for k, p in candidates.items()})
    files = [OUT / f"char{i}.npz" for i in range(3)] + [
        OUT / "estimates.npz",
        HERE / "language.py",
        HERE / "regression.py",
    ]
    write(
        OUT / "language_lock.json",
        {
            "chosen": pick,
            "detection_choice": detect,
            "training_duration_s": float(median),
            "calibration": check,
            "checksums": {f.name: digest(f) for f in files},
        },
    )
    print(
        "calibration",
        [
            (k, d["center"], d["iou50"], d["mean_ms"], d["p95_ms"])
            for k, d in check.items()
        ],
        "chosen",
        pick,
        flush=True,
    )


if __name__ == "__main__":
    main()
