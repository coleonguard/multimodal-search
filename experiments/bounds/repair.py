"""Exploratory action repair after observing the initial pooled merge rate."""

from itertools import product

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import action
from .data import OUT, SPECS, write
from .evaluate import action_metrics, errors, load


def reopen(paths, s, margin, sigma, min_steps):
    """Restore an intervening class only if its lead persists inside a predicted run."""
    y = np.repeat(paths[:, 0], paths[:, 2] - paths[:, 1])
    alt = gaussian_filter1d(s, sigma, axis=0, mode="nearest")
    local = alt.argmax(1)
    delta = alt.max(1) - alt[np.arange(len(y)), y]
    for c, i, j in action.runs(local):
        if i == 0 or j == len(y) or j - i < min_steps:
            continue
        old = y[i - 1]
        if (
            c != old
            and y[j] == old
            and (y[i:j] == old).all()
            and delta[i:j].mean() >= margin
        ):
            y[i:j] = c
    return action.runs(y)


def evaluate(item, ds, mode, param, config):
    path = action.proposals(item.s, item.b, mode, param, item.cache)
    if config:
        path = reopen(path, item.s, *config)
    kept = path[path[:, 0] < SPECS[ds][2]].copy()
    kept[:, 1:] = np.minimum(item.length, kept[:, 1:] * (item.fps // 5))
    return action.match(kept, item.gold, item.fps)


def tune(batch, ds, m, p):
    candidates = [None, *product((0.0, 0.025, 0.06, 0.12), (1.0, 2.0, 4.0), (2, 4))]

    def totals(config):
        c = sum(evaluate(d, ds, m, p, config)[0] for d in batch)
        return action_metrics(c)

    base = totals(None)
    options = [(v, totals(v)) for v in candidates]
    options = [
        (v, r)
        for v, r in options
        if r["f1"] >= base["f1"] - 2 and r["recall"] >= base["recall"] - 1
    ]
    return min(
        options, key=lambda t: (t[1]["splits"] + 3 * t[1]["merges"], -t[1]["f1"])
    )[0]


def main():
    plan = load(OUT / "action_lock.json")
    frozen = {}
    for ds in SPECS:
        config = []
        for j, m in enumerate(plan[ds]["selected"]):
            p = plan[ds]["config"][j][m]
            config.append(tune(list(action.samples(ds, j, "cal")), ds, m, p))
        frozen[ds] = config
    write(OUT / "gap_lock.json", frozen)
    res = {}
    for ds in SPECS:
        out = []
        for j, m in enumerate(plan[ds]["selected"]):
            p = plan[ds]["config"][j][m]
            for d in action.samples(ds, j, "test"):
                out.append([evaluate(d, ds, m, p, c) for c in [None, frozen[ds][j]]])
        res[ds] = out
    res["all"] = res["gtea"] + res["50salads"]
    report = {"settings": frozen}
    for ds, group in res.items():
        common = [sorted(set(a[1]) & set(b[1])) for a, b in group]
        report[ds] = {}
        for j, name in enumerate(("Selected", "Reopen")):
            counts = action_metrics(sum(item[j][0] for item in group))
            c = errors(
                [
                    item[j][1][k]
                    for item, ks in zip(group, common, strict=True)
                    for k in ks
                ]
            )
            report[ds][name] = {**counts, "common_edges": c}
    if (
        report["all"]["Selected"]["matched"]
        != load(OUT / "actions.json")["all"]["methods"]["Selected"]["matched"]
    ):
        raise ValueError("Baseline mismatch")
    print(frozen, report["all"])
    write(OUT / "repair.json", report)


if __name__ == "__main__":
    main()
