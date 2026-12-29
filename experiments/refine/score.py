"""Open reference times only after prediction. Keep fresh and development scores separate."""

import csv

import numpy as np

from experiments.bounds import data, evaluate, regression

from .corpus import OUT, cohort
from .run import inputs


def changes(a, b):
    return {
        "gained": int((~a & b).sum()),
        "lost": int((a & ~b).sum()),
        "retained": int((a & b).sum()),
        "neither": int((~a & ~b).sum()),
    }


def vector(v):
    return np.r_[evaluate.performance(v), v[:, 5].mean() * 100]


def paired(a, b, who):
    # Recompute percentiles from edges after whole-participant resampling.
    draws = [vector(b[j]) - vector(a[j]) for j in evaluate.bootstrap(who)]
    ci = evaluate.deltas(
        ["center_pp", "iou50_pp", "mean_ms", "p95_ms", "both1000_pp", "both500_pp"],
        vector(b) - vector(a),
        draws,
    )
    common = (a[:, 0] * b[:, 0]).astype(bool)
    return {
        "delta": ci,
        "moment": changes(a[:, 0].astype(bool), b[:, 0].astype(bool)),
        "both1000": changes(a[:, 6].astype(bool), b[:, 6].astype(bool)),
        "common_moments": {
            "old": regression.metric(a[common]),
            "new": regression.metric(b[common]),
        },
    }


def alternatives(first, backup, show):
    """Upper bounds. A hit requires a complete interval from a single candidate."""
    out = {"extra_candidates": int(show.sum())}
    for key, col in [("moment", 0), ("iou50", 1), ("both1000", 6)]:
        kept = first[:, col].astype(bool)
        recovered = ~kept & show & backup[:, col].astype(bool)
        out[key] = {
            "recovered": int(recovered.sum()),
            "either_pct": round(float(100 * (kept | recovered).mean()), 2),
        }
    return out


def error_breakdown(v):
    """Where does the total error come from? Condition only for this diagnostic."""
    hit = v[:, 0].astype(bool)
    edges = v[:, 3:5]
    tail = edges >= np.percentile(edges, 95)
    return {
        "hits": regression.metric(v[hit]) if hit.any() else None,
        "misses": regression.metric(v[~hit]) if (~hit).any() else None,
        "miss_share_abs_error_pct": (
            round(float(100 * edges[~hit].sum() / edges.sum()), 2)
            if edges.sum()
            else None
        ),
        "tail_edges": int(tail.sum()),
        "tail_edges_from_misses": int(tail[~hit].sum()),
    }


def extra_analysis(meta, estimates, results, chosen):
    mask = meta["weak"]
    confidence = meta["confidence"]
    coarse = estimates["Recheck2"]
    fine = estimates["Recheck4"]
    changed = np.abs(coarse - fine) > 1e-7
    if (changed & ~mask).any():
        raise ValueError("Confident boundary changed")
    quality = {}
    for key, w in [("uncertain", mask), ("higher_confidence", ~mask)]:
        subset = results[chosen][:, 3:5][w]
        quality[key] = {
            "n": int(w.sum()),
            "predicted_pct": round(float(100 * confidence[w].mean()), 2),
            "observed_pct": round(float(100 * (subset <= 1000).mean()), 2),
            "mean_ms": round(float(subset.mean()), 1),
            "p95_ms": round(float(np.percentile(subset, 95)), 1),
        }
    errors = results["Recheck4"][:, 3:5] - results["Recheck2"][:, 3:5]
    return {
        "edges_total": mask.size,
        "confidence": quality,
        "queried": int((meta["reads"] > 0).sum()),
        "extra_per_query": round(float(meta["reads"].mean()), 2),
        "extra_p95": float(np.percentile(meta["reads"], 95)),
        "original_per_query": round(float((2 * meta["duration"]).mean()), 2),
        "changed_queries": int(changed.any(1).sum()),
        "changed_edges": int(changed.sum()),
        "edges_closer": int((errors < -1e-6).sum()),
        "edges_farther": int((errors > 1e-6).sum()),
    }


def split(name, y, chosen):
    with (
        np.load(OUT / (name + "_metadata.npz")) as meta,
        np.load(OUT / (name + ".npz")) as est,
    ):
        scores = {k: regression.scores(y, est[k]) for k in est.files}
        pairs = [("Query", chosen)]
        if name == "test":
            pairs.extend(
                [("Recheck2", "Recheck4"), (chosen, "Recheck2"), ("Query", "Recheck4")]
            )
        inside = (y[:, 0] >= 1) & (y[:, 1] <= meta["duration"] - 1)
        supported = (y[:, 0] >= 0) & (y[:, 1] <= meta["duration"])
        result = {
            "participants": len(set(meta["who"])),
            "all": {k: regression.metric(v) for k, v in scores.items()},
            "error_breakdown": {
                k: error_breakdown(scores[k]) for k in ("Query", chosen)
            },
            "interior": {k: regression.metric(v[inside]) for k, v in scores.items()},
            "supported": {
                k: regression.metric(v[supported]) for k, v in scores.items()
            },
            "both_within_ms": {
                k: {
                    ms: round(float(100 * (v[:, 3:5].max(1) <= ms).mean()), 3)
                    for ms in range(0, 10001, 100)
                }
                for k, v in scores.items()
            },
            "pairs": {
                b + "-" + a: paired(scores[a], scores[b], meta["who"]) for a, b in pairs
            },
        }
        if name == "test":
            result["read"] = extra_analysis(meta, est, scores, chosen)
            # Post-hoc coverage diagnostic for retaining the existing scorer.
            result["query_with_5s"] = alternatives(
                scores["Query"],
                scores["5s"],
                np.any(np.abs(est["Query"] - est["5s"]) > 1e-7, axis=1),
            )
            result["alternatives"] = {}
            for key in ("5s", "Query"):
                distinct = np.any(np.abs(est[chosen] - est[key]) > 1e-7, axis=1)
                result["alternatives"][key] = {
                    "uncertain": alternatives(
                        scores[chosen], scores[key], distinct & meta["weak"].any(1)
                    ),
                    "all": alternatives(scores[chosen], scores[key], distinct),
                }

        print(name)
        for k, v in result["all"].items():
            print(
                k,
                [
                    v[key]
                    for key in (
                        "center",
                        "iou50",
                        "mean_ms",
                        "p95_ms",
                        "both500",
                        "both1000",
                    )
                ],
            )
        return result


def main():
    plan = evaluate.load(OUT / "lock.json")
    if inputs() != plan["checks"]:
        raise ValueError("Study changed")
    checks = evaluate.load(OUT / "predictions.json")
    for name, h in checks.items():
        if data.digest(OUT / name) != h:
            raise ValueError("Predictions changed")
    _, rows = cohort()
    with np.load(OUT / "screen.npz") as s, np.load(OUT / "test_metadata.npz") as t:
        accepted = [rows[j] for j in s["accepted"]]
        if not np.array_equal(t["who"], [r[1] for r in accepted]):
            raise ValueError("Wrong order")
        y = np.array([r[3:] for r in accepted])
    test = split("test", y, plan["selected"])
    with np.load(data.OUT / "char0.npz") as z:
        replay = split("replay", z["y"], plan["selected"])
    out = {
        "cohort": evaluate.load(OUT / "cohort.json"),
        "selected": plan["selected"],
        "test": test,
        "development": replay,
        "prediction_hashes": checks,
    }
    data.write(OUT / "results.json", out)
    with (OUT / "metrics.csv").open("w", newline="") as f:
        rows = [
            {"panel": name, "subset": key, "method": k, **stats}
            for name in ("test", "development")
            for key in ("all", "supported", "interior")
            for k, stats in out[name][key].items()
        ]
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
