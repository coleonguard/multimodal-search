"""Score both tasks, keeping full-query, matched and common-reference errors distinct."""

import json
import sys

import numpy as np

from . import action
from .data import HERE, OUT, SPECS, digest, write
from .regression import metric, scores


def load(p):
    return json.loads(p.read_text())


def errors(e):
    data = np.asarray(e)
    if not len(data):
        return {"n": 0}
    return {
        "n": len(data),
        "mean_ms": round(float(data.mean()), 1),
        "p95_ms": round(float(np.percentile(data, 95)), 1),
        "start_mean_ms": round(float(data[:, 0].mean()), 1),
        "start_p95_ms": round(float(np.percentile(data[:, 0], 95)), 1),
        "end_mean_ms": round(float(data[:, 1].mean()), 1),
        "end_p95_ms": round(float(np.percentile(data[:, 1], 95)), 1),
    }


def bootstrap(who, rep=2000, seed=202612):
    actors = np.unique(who)
    groups = [np.flatnonzero(who == person) for person in actors]
    rng = np.random.default_rng(seed)
    for batch in rng.integers(len(groups), size=(rep, len(groups))):
        yield np.concatenate([groups[k] for k in batch])


def deltas(keys, point, draws):
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    return {
        k: [round(float(n), 2) for n in triple]
        for k, triple in zip(keys, zip(point, lo, hi, strict=True), strict=True)
    }


def performance(v):
    e = v[:, 3:5]
    return np.array(
        [
            v[:, 0].mean() * 100,
            v[:, 1].mean() * 100,
            e.mean(),
            np.percentile(e, 95),
            v[:, 6].mean() * 100,
        ]
    )


def language():
    lock = load(OUT / "language_lock.json")
    for name, h in lock["checksums"].items():
        if digest((HERE if name.endswith(".py") else OUT) / name) != h:
            raise ValueError("Changed input " + name)
    with np.load(OUT / "char0.npz") as d:
        y, who, duration = d["y"], d["who"], d["x"][:, 0]
    with np.load(OUT / "estimates.npz") as estimates:
        results = {k: scores(y, estimates[k]) for k in estimates.files}
    chosen = lock["chosen"]
    masks = {
        "all": np.ones(len(y), bool),
        "interior": (y[:, 0] >= 1) & (y[:, 1] <= duration - 1),
        "within_support": (y[:, 0] >= 0) & (y[:, 1] <= duration),
        "same_M2_moment": results["M2"][:, 0].astype(bool),
        "both_match_iou50": (results["M2"][:, 1] * results[chosen][:, 1]).astype(bool),
    }
    summary = {
        m: {k: metric(r[mask]) for k, r in results.items()} for m, mask in masks.items()
    }
    a, b = results["M2"], results[chosen]
    pairs = [performance(b[i]) - performance(a[i]) for i in bootstrap(who)]
    ci = deltas(
        ["center_pp", "iou50_pp", "mean_ms", "p95_ms", "both1000_pp"],
        performance(b) - performance(a),
        pairs,
    )
    out = {
        "split": load(OUT / "split.json"),
        "lock": lock,
        "intervals": ci,
        "by_subset": summary,
        "labels_beyond_support": int(np.sum(y[:, 1] > duration)),
    }
    write(OUT / "language.json", out)
    print(chosen, ci)
    for k, r in summary["all"].items():
        print(
            k,
            [r[name] for name in ("center", "iou50", "mean_ms", "p95_ms", "both1000")],
        )


def action_metrics(c):
    g, p, tp, fine, split, merge = map(int, c)
    return {
        "events": g,
        "proposals": p,
        "matched": tp,
        "missed": g - tp,
        "extra": p - tp,
        "precision": round(100 * tp / max(1, p), 2),
        "recall": round(100 * tp / g, 2),
        "f1": round(200 * tp / (g + p), 2),
        "both500_recall": round(100 * fine / g, 2),
        "both500_f1": round(200 * fine / (g + p), 2),
        "splits": split,
        "merges": merge,
        "splits_per100": round(100 * split / g, 2),
        "merges_per100": round(100 * merge / g, 2),
    }


def choose(ds, fold, params):
    # Each outer test fold has its own fitted scores and untouched calibration fold.
    batch = list(action.samples(ds, fold, "cal"))

    def utility(method):
        c = sum(
            action.match(action.predict(d, ds, method, params[method]), d.gold, d.fps)[
                0
            ]
            for d in batch
        )
        return ((c[2] + c[3]) / (c[0] + c[1]), -c[4] - c[5])

    return max(action.METHODS, key=utility)


def lock_actions():
    plan = {}
    for ds in SPECS:
        folder = OUT / ds
        cfg = load(folder / "settings.json")
        if cfg["code"] != digest(HERE / "action.py"):
            raise ValueError("Decoder changed")
        plan[ds] = {
            "config": cfg["folds"],
            "selected": [choose(ds, j, p) for j, p in enumerate(cfg["folds"])],
            "input_sha": {p.name: digest(p) for p in sorted(folder.glob("*"))},
        }
    plan["code"] = {
        f: digest(HERE / f) for f in ("data.py", "action.py", "evaluate.py")
    }
    write(OUT / "action_lock.json", plan)
    print({ds: plan[ds]["selected"] for ds in SPECS})


def eval_actions():
    plan = load(OUT / "action_lock.json")
    if any(digest(HERE / k) != v for k, v in plan["code"].items()):
        raise ValueError("Evaluation code changed")
    records = []
    for ds in SPECS:
        if any(digest(OUT / ds / k) != v for k, v in plan[ds]["input_sha"].items()):
            raise ValueError("Action input changed")
        for j, cfg in enumerate(plan[ds]["config"]):
            pick = plan[ds]["selected"][j]
            for d in action.samples(ds, j, "test"):
                vals = {}
                for name in action.METHODS:
                    p = action.predict(d, ds, name, cfg[name])
                    vals[name] = action.match(p, d.gold, d.fps)
                vals["Selected"] = vals[pick]
                records.append((ds, d.actor, d.vid, vals))
    if len({(r[0], r[2]) for r in records}) != len(records) or len(records) != 78:
        raise ValueError("Missing or duplicated test video")
    report = {"lock": plan}
    for label in ("all", *SPECS):
        used = [r for r in records if label == "all" or r[0] == label]
        names = (*action.METHODS, "Selected")
        counts = {k: np.stack([r[3][k][0] for r in used]) for k in names}
        err = {
            k: {(i, j): e for i, r in enumerate(used) for j, e in r[3][k][1].items()}
            for k in names
        }
        common = set.intersection(*(set(v) for v in err.values()))
        rows = {
            k: {
                **action_metrics(counts[k].sum(0)),
                "matched_edges": errors(list(err[k].values())),
                "common_edges": errors([err[k][h] for h in sorted(common)]),
            }
            for k in names
        }
        people = np.array([r[1] for r in used])
        report[label] = {
            "videos": len(used),
            "subjects": len(set(people)),
            "methods": rows,
        }
        print(
            label,
            [
                (k, r["f1"], r["splits"], r["merges"], r["common_edges"].get("mean_ms"))
                for k, r in rows.items()
            ],
        )
        if label == "all":
            # Hold dataset mix fixed at the source-group level when resampling.
            indices = [np.flatnonzero([r[0] == ds for r in used]) for ds in SPECS]
            draws = [
                bootstrap(people[ix], seed=202612 + n) for n, ix in enumerate(indices)
            ]

            def diff(ix, counts=counts):
                def numbers(method):
                    g, p, m, b, s, v = counts[method][ix].sum(0)
                    return np.array(
                        [200 * m / (g + p), 100 * b / g, 100 * s / g, 100 * v / g]
                    )

                return numbers("Selected") - numbers("Raw")

            reps = [
                diff(
                    np.concatenate(
                        [ix[js] for ix, js in zip(indices, jsamp, strict=True)]
                    )
                )
                for jsamp in zip(*draws, strict=True)
            ]
            report["intervals"] = deltas(
                ["f1_pp", "both500_pp", "splits_per100", "merges_per100"],
                diff(slice(None)),
                reps,
            )
    write(OUT / "actions.json", report)


if __name__ == "__main__":
    {"language": language, "lock": lock_actions, "actions": eval_actions}[sys.argv[1]]()
