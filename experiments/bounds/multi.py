"""Test repeated moments on fresh QVHighlights sources. No timing claims here."""

import sys
from itertools import product
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import gaussian_filter1d

from experiments.audit import source
from experiments.pilot import leakage, methods, metrics, run
from experiments.pilot.methods import Hit

from .action import decode, runs
from .data import HERE, OUT, digest, write
from .evaluate import load
from .fresh import DIR, rows

# Keep the original calibrated M2. The previous 202 pilot queries are never used here.
GRID = {
    "M2": [None],
    "TopOne": [None],
    "Suppress": [0.1, 0.25, 0.5, 0.75],
    "Valleys": list(product((0.1, 0.25, 0.5), (-0.4, 0, 0.4), (1, 2, 3))),
    "Path": list(product((0, 0.25, 0.5, 0.75, 1.0), (0.2, 0.5, 1.0, 2.0), (0.0, 1.0))),
}


def examples(stage):
    if stage == "calibration":
        removed, _ = leakage.screen()
        removed.update(
            v.rsplit("_", 2)[0]
            for v in load(DIR / "screen.json")["calibration_conflicts"]
        )
        data = run.inputs("calibration", removed)
    else:
        data = []
        with np.load(DIR / "visual.npz") as z, np.load(DIR / "text.npz") as t:
            for r in rows():
                x, q = z[r["vid"]], t[str(r["qid"])]
                data.append(
                    run.Example(
                        r["qid"],
                        source(r),
                        r["relevant_windows"],
                        x,
                        q,
                        x @ q,
                        methods.windows(x, q),
                    )
                )
    cfg = load(HERE.parent / "pilot" / "lock.json")["params"]
    for d in data:
        base = run.predict(d, "M2", cfg)[0]
        allowed = np.zeros(len(d.x), bool)
        seed = np.zeros(len(d.x), bool)
        for h in d.hits:
            a, b = methods.limits(d.s, h, "adaptive")
            allowed[a:b] = True
            seed[h.start : h.end] = True
        center = np.median(d.s[allowed])
        z = (d.s - center) / max(float(d.s[allowed].std()), 1e-6)
        yield SimpleNamespace(
            source=d.source,
            qid=d.qid,
            gold=d.gold,
            base=base,
            allowed=allowed,
            seed=seed,
            z=z,
            soft=gaussian_filter1d(z, 0.75, mode="nearest"),
        )


def suppress(hits, limit):
    retained = []
    for h in hits:
        if all(
            min(h.end, p.end) - max(h.start, p.start)
            < limit * min(h.end - h.start, p.end - p.start)
            for p in retained
        ):
            retained.append(h)
    return retained


def valleys(d, limit, level, width):
    result = []
    for h in suppress(d.base, limit):
        a, b = h.start, h.end
        # Split at most once, at the strongest interior dip between two peaks.
        choices = []
        for flag, i, j in runs(d.soft[a:b] < level):
            if flag and i >= 3 and j <= b - a - 3 and j - i >= width:
                left = d.soft[a : a + i].max()
                right = d.soft[a + j : b].max()
                trough = d.soft[a + i : a + j].mean()
                if min(left, right) > 0.7:
                    choices.append(
                        (min(left, right) - trough, a + i, a + j, left >= right)
                    )
        if not choices:
            result.append(h)
            continue
        _, i, j, left = max(choices)
        result.append(Hit(a, i, h.score - (0 if left else 0.005)))
        result.append(Hit(j, b, h.score - (0.005 if left else 0)))
    return sorted(result, key=lambda h: -h.score)[:10]


def path(d, threshold, penalty, sigma):
    s = gaussian_filter1d(d.z, sigma, mode="nearest") if sigma else d.z
    evidence = np.where(d.allowed, s - threshold, -1e4)
    state = decode(
        np.stack((np.zeros_like(s), evidence), axis=1), np.full(len(s) - 1, penalty)
    )
    hits = []
    for v, a, b in runs(state):
        if v and d.seed[a:b].any():
            score = float(s[a:b].mean() + 0.25 * s[a:b].max() + 0.15 * np.log(b - a))
            hits.append(Hit(int(a), int(b), score))
    return sorted(hits, key=lambda h: -h.score)[:10]


def predict(d, name, param):
    if name == "M2":
        return d.base
    if name == "TopOne":
        return d.base[:1]
    if name == "Suppress":
        return suppress(d.base, param)
    if name == "Valleys":
        return valleys(d, *param)
    return path(d, *param)


def summarize(data, outputs):
    r, h, _ = metrics.aggregate(data, outputs)
    keep = (
        "events",
        "matches",
        "misses",
        "predictions",
        "split_refs",
        "merge_predictions",
        "r1_50",
        "r3_50",
        "r1_70",
        "r3_70",
        "map50_pct",
        "multi_map50_pct",
        "empty_queries",
    )
    result = {k: r[k] for k in keep}
    result["f1"] = round(200 * r["matches"] / (r["events"] + r["predictions"]), 2)
    result["extra"] = r["predictions"] - r["matches"]
    positive = [
        (d, hits) for d, hits in zip(data, outputs, strict=True) if len(d.gold) > 1
    ]
    result["multi_events"] = sum(len(d.gold) for d, _ in positive)
    result["multi_matches"] = sum(
        metrics.event_stats(hits, d.gold)[0]["matches"] for d, hits in positive
    )
    return result, h


def tune():
    data = list(examples("calibration"))
    chosen = {}
    baseline = summarize(data, [d.base for d in data])[0]

    def score(r):
        # Protect coverage, including repeats, before rewarding fewer errors.
        feasible = (
            r["matches"] >= 0.95 * baseline["matches"]
            and r["r1_50"] >= baseline["r1_50"] - 3
            and r["multi_matches"] >= 0.90 * baseline["multi_matches"]
        )
        loss = (
            r["split_refs"]
            + 2 * r["merge_predictions"]
            + 0.5 * r["extra"]
            + r["misses"]
        ) / r["events"]
        return feasible, r["f1"] - 50 * loss, r["r1_50"]

    for name, grid in GRID.items():
        tried = [
            (param, summarize(data, [predict(d, name, param) for d in data])[0])
            for param in grid
        ]
        param, result = max(tried, key=lambda pair: score(pair[1]))
        chosen[name] = {
            "config": param,
            "calibration": result,
            "feasible": bool(score(result)[0]),
        }
        print(
            name,
            param,
            result["matches"],
            result["f1"],
            result["split_refs"],
            result["merge_predictions"],
            flush=True,
        )
    pick = max(
        ["M2", "Suppress", "Valleys", "Path"],
        key=lambda k: score(chosen[k]["calibration"]),
    )
    write(
        DIR / "lock.json",
        {
            "selected": pick,
            "methods": chosen,
            "calibration_queries": len(data),
            "code": digest(HERE / "multi.py"),
        },
    )
    print("chosen", pick, flush=True)


def evaluate():
    lock = load(DIR / "lock.json")
    if lock["code"] != digest(HERE / "multi.py"):
        raise ValueError("Parameters changed")
    data = list(examples("test"))
    out = {"lock": lock, "profile": run.scope(data), "methods": {}}
    heads = {}
    for name, method in lock["methods"].items():
        predictions = [predict(d, name, method["config"]) for d in data]
        report, heads[name] = summarize(data, predictions)
        out["methods"][name] = report
        print(name, report, flush=True)
    out["paired"] = metrics.paired(data, heads["M2"], heads[lock["selected"]])
    write(OUT / "multi.json", out)


if __name__ == "__main__":
    {"tune": tune, "evaluate": evaluate}[sys.argv[1]]()
