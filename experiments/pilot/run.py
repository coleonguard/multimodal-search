"""Tune on calibration sources once, then evaluate a locked, paired comparison."""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from experiments.audit import source

from . import metrics
from .leakage import screen
from .methods import ARMS, Hit, fixed, nms, refine, windows
from .prepare import RUN, sha, splits

LOCK = RUN / "lock.json"
MANIFEST = "902760ccba3fd885b4a5c8b74457e171ff3ccb2d59e0dc223144004712f6848f"
GRIDS = {
    "M1": [
        {"high": h, "low": l, "kernel": k}
        for h, l, k in product((0.85, 0.95), (0.5, 0.7), (1, 3))
    ],
    "M2": [
        {"flank": f, "weight": w, "prior": p}
        for f, w, p in product((1, 2, "scaled"), (0.25, 0.75), (3, 12, 30))
    ],
    "M3": [
        {"mix": m, "level": t} for m, t in product((0.25, 0.5, 0.75), (0.4, 0.55, 0.7))
    ],
}
WIDTHS = [5, 9, 13, 17, 21, 29, 41, 65]


@dataclass
class Example:
    qid: int
    source: str
    gold: list
    x: np.ndarray
    q: np.ndarray
    s: np.ndarray
    hits: list


def save(path, result):
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def fingerprint():
    paths = [RUN / x for x in ("visual.npz", "text.npz", "availability.json")]
    paths += [
        Path(__file__).with_name(v + ".py")
        for v in ("run", "metrics", "methods", "prepare", "leakage")
    ]
    paths += [Path("experiments/audit.py"), Path("experiments/sources.json")]
    return {p.name: sha(p) for p in paths}


def inputs(group, exclude=()):
    if sha(RUN / "availability.json") != MANIFEST:
        raise ValueError("The frozen availability manifest changed")
    rows = [r for r in splits()[group] if source(r) not in exclude]
    data = []
    with (
        np.load(RUN / "visual.npz", allow_pickle=False) as cache,
        np.load(RUN / "text.npz", allow_pickle=False) as queries,
    ):
        for r in rows:
            x, q = cache[r["vid"]], queries[str(r["qid"])]
            if not r["relevant_windows"] or not 0 <= r["duration"] - len(x) <= 1:
                raise ValueError("Unexpected label or coverage")
            data.append(
                Example(
                    r["qid"],
                    source(r),
                    r["relevant_windows"],
                    x,
                    q,
                    x @ q,
                    windows(x, q),
                )
            )
    return data


def predict(d, arm, cfg, context="adaptive"):
    if arm == "B0":
        return d.hits, 0
    if arm == "NMS":
        return nms(d.hits), 0
    if arm == "Fixed":
        return fixed(d.hits, len(d.x), cfg["width"]), 0
    return refine(d.x, d.s, d.hits, arm, cfg, context)


def objective(data, arm, cfg):
    scores = np.stack([metrics.headline(predict(d, arm, cfg)[0], d.gold) for d in data])
    return metrics.summary(scores)


def rank(row):
    return row["r1_50"], row["r1_70"], row["miou1"]


def tune():
    excluded, checks = screen()
    data = inputs("calibration", excluded)
    params = {}
    trials = {}
    for arm, grid in GRIDS.items():
        trials[arm] = [{"config": p, **objective(data, arm, {arm: p})} for p in grid]
        params[arm] = max(trials[arm], key=rank)["config"]
        print(arm, params[arm], flush=True)
    trials["Fixed"] = [
        {"width": w, **objective(data, "Fixed", {"width": w})} for w in WIDTHS
    ]
    params["width"] = max(trials["Fixed"], key=rank)["width"]
    scores = {
        arm: objective(data, arm, params) for arm in ("B0", "NMS", "Fixed", *ARMS)
    }
    winner = max(ARMS, key=lambda k: rank(scores[k]))
    lock = {
        "calibration": scope(data),
        "screen": checks,
        "champion": winner,
        "params": params,
        "scores": scores,
        "trials": trials,
        "fingerprints": fingerprint(),
    }
    save(LOCK, lock)
    print("Calibration only", scores, flush=True)
    print("Locked", winner, sha(LOCK), flush=True)


def scope(data):
    return {
        "queries": len(data),
        "sources": len({d.source for d in data}),
        "events": sum(len(d.gold) for d in data),
        "multi_queries": sum(len(d.gold) > 1 for d in data),
    }


def diagnostic(data, arm, params):
    scores = []
    for d in data:
        for a, b in d.gold:
            left = max(0, min(len(d.x) - 5, int((a + b - 5) / 2)))
            h = Hit(left, left + 5, 0.0)
            p, _ = predict(replace(d, hits=[h]), arm, params)
            scores.append(metrics.headline(p, [[a, b]]))
    return {
        k: v
        for k, v in metrics.summary(np.stack(scores)).items()
        if not k.startswith("r3")
    }


def compare(data, arm, params, context="adaptive", dump=None):
    out, reads = [], []
    for d in data:
        pred, count = predict(d, arm, params, context)
        out.append(pred)
        reads.append(count)
        if dump is not None:
            dump.write(
                json.dumps(
                    {"qid": d.qid, "arm": arm, "pred": [asdict(p) for p in pred]}
                )
                + "\n"
            )
    stats, heads, err = metrics.aggregate(data, out)
    stats["mean_local_frames"] = round(float(np.mean(reads)), 2)
    return stats, heads, err


def benchmark(data, params):
    """Warm post-retrieval wall time. Excludes text, hit retrieval, disk and network."""
    arms = ("NMS", "Fixed", *ARMS)
    ns = {a: [] for a in arms}
    rng = np.random.default_rng(21)
    for epoch in range(4):
        for i in rng.permutation(len(data)):
            d = data[i]
            for arm in rng.permutation(arms).tolist():
                start = perf_counter_ns()
                predict(d, arm, params)
                elapsed = perf_counter_ns() - start
                if epoch:
                    ns[arm].append(elapsed)
    return {
        a: {
            "p50_ms": round(float(np.percentile(v, 50)) / 1e6, 3),
            "p95_ms": round(float(np.percentile(v, 95)) / 1e6, 3),
        }
        for a, v in ns.items()
    }


def evaluate():
    lock = json.loads(LOCK.read_text())
    if lock["fingerprints"] != fingerprint():
        raise ValueError("Inputs or code changed after calibration")
    params, chosen = lock["params"], lock["champion"]
    data = inputs("pilot")
    report = {
        "lock_sha256": sha(LOCK),
        "scope": scope(data),
        "chosen": chosen,
        "params": params,
        "comparison": {},
        "paired": {},
        "contexts": {},
        "retrieval": {},
    }
    all_heads = {}
    errors = {}
    with (RUN / "pilot_predictions.jsonl").open("w") as f:
        for arm in ("B0", "NMS", "Fixed", *ARMS):
            stats, heads, err = compare(data, arm, params, dump=f)
            report["comparison"][arm] = stats
            all_heads[arm] = heads
            errors[arm] = err
            print(arm, metrics.summary(heads), flush=True)
    for base in ("B0", "Fixed"):
        shared = sorted(errors[base].keys() & errors[chosen].keys())
        report["paired"][base] = {
            "query_rates": metrics.paired(data, all_heads[base], all_heads[chosen]),
            "common_matches": {
                k: metrics.error_stats([errors[k][i] for i in shared])
                for k in (base, chosen)
            },
        }
    for name, options in [
        ("stride1", {}),
        ("stride5", {"stride": 5}),
        ("max5", {"mode": "max"}),
        ("width1", {"width": 1}),
    ]:
        variant = (
            data
            if not options
            else [replace(d, hits=windows(d.x, d.q, **options)) for d in data]
        )
        report["retrieval"][name] = metrics.retrieval(variant)
        if name.startswith("stride"):
            report["contexts"][name] = {"B0": compare(variant, "B0", params)[0]}
            for context in (5, 21, 65, "adaptive"):
                report["contexts"][name][str(context)] = compare(
                    variant, chosen, params, context
                )[0]
    # Midpoints use labels only in this explicitly separated diagnostic.
    report["oracle_midpoint_per_event"] = {
        a: diagnostic(data, a, params) for a in ("B0", "Fixed", chosen)
    }
    report["warm_postprocess"] = benchmark(data, params)
    save(RUN / "results.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("tune", "evaluate"))
    args = p.parse_args()
    tune() if args.stage == "tune" else evaluate()
