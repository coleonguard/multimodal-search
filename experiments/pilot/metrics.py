"""All input times are clip-relative seconds. Half-open intervals."""

from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from .methods import limits


def overlaps(pred, gold):
    p = np.array([[h.start, h.end] for h in pred], float).reshape(-1, 2)
    g = np.asarray(gold, float)
    inter = np.maximum(
        0, np.minimum(p[:, 1, None], g[:, 1]) - np.maximum(p[:, 0, None], g[:, 0])
    )
    lp = (p[:, 1] - p[:, 0])[:, None]
    lg = g[:, 1] - g[:, 0]
    return inter / (lp + lg - inter), inter >= 0.5 * np.minimum(lp, lg)


def headline(pred, gold):
    mat, _ = overlaps(pred, gold)
    top = mat[:1].max(initial=0.0)
    three = mat[:3].max(initial=0.0)
    return np.array([top >= 0.5, top >= 0.7, top, three >= 0.5, three >= 0.7], float)


def ap50(mat):
    """Uninterpolated AP over the returned list. One new reference per rank."""
    free = np.ones(mat.shape[1], bool)
    matched = 0
    total = 0.0
    for rank, row in enumerate(mat, 1):
        i = int(np.argmax(row * free))
        if free[i] and row[i] >= 0.5:
            matched += 1
            total += matched / rank
            free[i] = False
    return total / mat.shape[1]


def event_stats(pred, gold):
    mat, links = overlaps(pred, gold)
    pi, gi = linear_sum_assignment(np.where(mat >= 0.5, mat, 0.0), maximize=True)
    errs = {
        int(j): (
            1000 * abs(pred[i].start - gold[j][0]),
            1000 * abs(pred[i].end - gold[j][1]),
        )
        for i, j in zip(pi, gi)
        if mat[i, j] >= 0.5
    }
    counts = Counter(
        events=len(gold),
        predictions=len(pred),
        matches=len(errs),
        misses=len(gold) - len(errs),
        split_refs=int((links.sum(0) > 1).sum()),
        merge_predictions=int((links.sum(1) > 1).sum()),
        empty_queries=int(not pred),
    )
    return counts, errs, ap50(mat)


def error_stats(errors):
    if not errors:
        return {"n": 0}
    x = np.asarray(errors)
    return {
        "n": len(x),
        "mean_start_ms": round(float(x[:, 0].mean()), 1),
        "mean_end_ms": round(float(x[:, 1].mean()), 1),
        "p95_start_ms": round(float(np.percentile(x[:, 0], 95)), 1),
        "p95_end_ms": round(float(np.percentile(x[:, 1], 95)), 1),
    }


def aggregate(data, outputs):
    heads = []
    all_err = {}
    counts = Counter()
    ap = []
    multi = []
    for item, pred in zip(data, outputs, strict=True):
        gold = item.gold
        heads.append(headline(pred, gold))
        c, e, a = event_stats(pred, gold)
        counts.update(c)
        all_err.update({(item.qid, i): v for i, v in e.items()})
        ap.append(a)
        if len(gold) > 1:
            multi.append(a)
    heads = np.stack(heads)
    stats = dict(counts)
    stats.update(summary(heads))
    stats["map50_pct"] = round(100 * float(np.mean(ap)), 2)
    stats["multi_map50_pct"] = round(100 * float(np.mean(multi)), 2) if multi else None
    stats["matched"] = error_stats(list(all_err.values()))
    for tol in (250, 500):
        n = sum(max(pair) <= tol for pair in all_err.values())
        stats[f"both_{tol}ms_pct"] = round(100 * n / counts["events"], 2)
    return stats, heads, all_err


KEYS = ["r1_50", "r1_70", "miou1", "r3_50", "r3_70"]


def summary(values):
    return {
        k: round(100 * float(v), 2) for k, v in zip(KEYS, values.mean(0), strict=True)
    }


def paired(data, reference, challenger, draws=5000):
    # Resample whole source groups; recompute query-weighted rates in each draw.
    groups, idx = np.unique([d.source for d in data], return_inverse=True)
    size = np.bincount(idx)
    differences = challenger - reference
    totals = np.zeros((len(groups), len(KEYS)))
    np.add.at(totals, idx, differences)
    rng = np.random.default_rng(29)
    sample = rng.integers(0, len(groups), size=(draws, len(groups)))
    rates = totals[sample].sum(1) / size[sample].sum(1)[:, None]
    intervals = np.percentile(rates, [2.5, 97.5], axis=0)
    return {
        k: {
            "delta_pp": v,
            "ci95_pp": [round(100 * float(y), 2) for y in intervals[:, i]],
        }
        for i, (k, v) in enumerate(summary(differences).items())
    }


def retrieval(data):
    result = {}
    for k in (1, 3, 10):
        t = Counter()
        for d in data:
            hits = d.hits[:k]
            t["center"] += any(
                l <= (h.start + h.end) / 2 < r for h in hits for l, r in d.gold
            )
            t["overlap"] += any(
                h.start < r and h.end > l for h in hits for l, r in d.gold
            )
            for width in (5, 21, 65, "adaptive"):
                windows = [limits(d.s, h, width) for h in hits]
                t[f"contains_{width}"] += any(
                    a <= l and b >= r for a, b in windows for l, r in d.gold
                )
        result[f"top{k}"] = {m: round(100 * v / len(data), 2) for m, v in t.items()}
    return result
