"""Score only sealed predictions. Keep direct and broader panels separate."""

import csv
from collections import OrderedDict

import numpy as np

from experiments.bounds import data, evaluate, regression
from experiments.refine import corpus, score

from . import calibrate, predict
from .panel import OUT


def references(index):
    lines = corpus.asset("raw_test.txt", False).read_text().splitlines()
    result = []
    for v, i in zip(index["vid"], index["line"], strict=True):
        src, a, b = lines[i].split("##")[0].split()
        if src != v or float(a) >= float(b):
            raise ValueError("Source or reference mismatch")
        result.append([float(a), float(b)])
    return np.array(result)


def stats(y, p):
    # Pad absent alternatives with a miss. Never borrow a start from a different candidate.
    v = regression.scores(y, p[:, 0])
    m = regression.metric(v)
    valid = np.isfinite(p[:, :, 0])
    all_scores = np.stack(
        [regression.scores(y, r) for r in p.transpose(1, 0, 2)], axis=1
    )
    anyhit = np.any((all_scores[:, :, [0, 1, 6]] == 1) & valid[:, :, None], axis=1)
    m.update(
        moment_hits=int(v[:, 0].sum()),
        span_hits=int(v[:, 1].sum()),
        tight_hits=int(v[:, 6].sum()),
        top3_hits=int(anyhit[:, 0].sum()),
        top3=round(100 * anyhit[:, 0].mean(), 2),
        iou50_top3=round(100 * anyhit[:, 1].mean(), 2),
        both1000_top3=round(100 * anyhit[:, 2].mean(), 2),
        mean_returned=round(float(valid.sum(1).mean()), 3),
    )
    total = 0.0
    for intervals in p:
        right = 0.0
        for a, b in sorted((a, b) for a, b in intervals if np.isfinite(a)):
            total += max(0, b - max(right, a))
            right = max(b, right)
    m["mean_union_s"] = round(total / len(y), 3)
    m["mean_first_width_s"] = round(float((p[:, 0, 1] - p[:, 0, 0]).mean()), 3)
    return m, v, anyhit[:, 0]


def pair(old, new, who):
    _, a, va = old
    _, b, vb = new
    # Recompute p95 on each paired participant resample, including any misses.
    common = (a[:, 0] * b[:, 0]).astype(bool)
    result = {
        "moment": score.changes(a[:, 0].astype(bool), b[:, 0].astype(bool)),
        "common_moments": {
            "old": regression.metric(a[common]),
            "new": regression.metric(b[common]),
        }
        if common.any()
        else None,
        "delta": evaluate.deltas(
            ["center_pp", "iou50_pp", "mean_ms", "p95_ms", "both1000_pp", "both500_pp"],
            score.vector(b) - score.vector(a),
            [score.vector(b[j]) - score.vector(a[j]) for j in evaluate.bootstrap(who)],
        ),
    }
    delta = vb.astype(float) - va.astype(float)
    draws = [delta[j].mean() * 100 for j in evaluate.bootstrap(who)]
    result["delta"]["top3_pp"] = [
        round(float(delta.mean() * 100), 2),
        *np.percentile(draws, [2.5, 97.5]).round(2).tolist(),
    ]
    result["three"] = score.changes(va, vb)
    return result


def report(name, pred, index, primary):
    y = references(index)
    who = index["who"]
    duration = index["duration"]
    masks = {
        "all": np.ones(len(y), dtype=bool),
        "covered": (y[:, 0] >= 0) & (y[:, 1] <= duration),
        "interior": (y[:, 0] >= 1) & (y[:, 1] <= duration - 1),
    }
    rows = {}
    contrasts = {}
    for label, keep in masks.items():
        if not keep.any():
            continue
        measures = {key: stats(y[keep], p[keep]) for key, p in pred.items()}
        rows[label] = {k: v[0] for k, v in measures.items()}
        a, b = primary
        pairs = [(a, b), (a, "Learned")]
        if label == "all":
            if name == "direct":
                pairs.extend(
                    [
                        (a, method)
                        for method in [
                            "Diverse",
                            "Query",
                            "Joint",
                            "IV-MultiPrior",
                            "IV-Learned",
                        ]
                    ]
                )
                pairs.extend([("Matched", "Joint"), ("MatchedLearned", "JointLearned")])
            else:
                pairs.extend([(a, "IV5Diverse"), ("PriorOnly", b), ("Multi", b)])
        contrasts[label] = {
            f"{right}_vs_{left}": pair(measures[left], measures[right], who[keep])
            for left, right in pairs
        }
    return {
        "queries": len(y),
        "videos": len(set(index["vid"])),
        "participants": len(set(who)),
        "results": rows,
        "comparisons": contrasts,
    }


def panels():
    # Both predictions must be sealed before reading any shared labels.
    broad, bi, bmeta = predict.load_sealed("broad")
    direct, di, dmeta = predict.load_sealed("direct")
    mapping = {n: i for i, n in enumerate(bi["line"])}
    ids = np.array([mapping[n] for n in di["line"]])
    for field in ["vid", "who"]:
        np.testing.assert_array_equal(bi[field][ids], di[field])
    for k in ["IV5", "MultiPrior", "Learned"]:
        direct[k if k == "IV5" else "IV-" + k] = broad[k][ids]
    return OrderedDict([("direct", (direct, di, dmeta)), ("broad", (broad, bi, bmeta))])


def main():
    plan = calibrate.verify()
    result = {}
    with (OUT / "metrics.csv").open("w", newline="") as f:
        writer = None
        for name, (pred, index, meta) in panels().items():
            rec = report(name, pred, index, plan["primary"][name])
            rec["screening"] = meta["checks"]
            for split, rows in rec["results"].items():
                for k, r in rows.items():
                    if writer is None:
                        writer = csv.writer(f)
                        writer.writerow(["panel", "population", "method", *r])
                    writer.writerow([name, split, k, *r.values()])
                    if split == "all":
                        print(
                            name,
                            k,
                            *(
                                r[m]
                                for m in (
                                    "n",
                                    "moment_hits",
                                    "center",
                                    "top3",
                                    "iou50",
                                    "mean_ms",
                                    "p95_ms",
                                    "both1000",
                                )
                            ),
                        )
            result[name] = rec
    data.write(OUT / "results.json", result)


if __name__ == "__main__":
    main()
