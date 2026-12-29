"""Compare confidence-based edge choices, local search and broader time estimates."""

from itertools import product

import numpy as np

from experiments.bounds import data
from experiments.bounds.regression import metric, scores

from .corpus import OUT

BASE = ("5s", "M2", "Anchor", "Query")


def fallback(candidate, original):
    """If independently chosen edges cross, return the intact original interval."""
    return np.where(
        (candidate[:, 1] - candidate[:, 0] >= 0.5)[:, None], candidate, original
    )


def prob(near, interval):
    at = np.rint(interval * 2).astype(int).clip(0, near.shape[-1] - 1)
    return np.take_along_axis(near, at[:, :, None], axis=2)[:, :, 0]


def gate(p, near, margin):
    # Preserve the query-aware boundary unless another observed hit has a clear lead.
    choices = np.stack([p[k] for k in ("Query", "5s", "Anchor", "M2")], axis=2)
    support = np.stack(
        [prob(near, p[k]) for k in ("Query", "5s", "Anchor", "M2")], axis=2
    )
    support[:, :, 0] += margin
    pred = np.take_along_axis(choices, support.argmax(2)[:, :, None], axis=2)[:, :, 0]
    return fallback(pred, p["Query"])


def risks(cdf):
    # On either time axis the derivative of expected absolute error is 2 F(t) - 1.
    diff = (2 * cdf - 1) * 0.5
    cost = np.zeros_like(diff)
    cost[:, 0, 1:] = np.cumsum(diff[:, 0, :-1], axis=-1)
    cost[:, 1, :-1] = np.cumsum(diff[:, 1, :0:-1], axis=-1)[:, ::-1]
    return cost


def choose(cost, near, duration, ref, weight, bias, radius):
    t = np.arange(cost.shape[2])[None, None, :] * 0.5
    offset = np.abs(t - ref[:, :, None])
    ok = (t <= duration[:, None, None]) & (offset <= radius)
    ok[:, 0, :] &= t[:, 0, :] < duration[:, None]
    ok[:, 1, 0] = False
    loss = cost - weight * near + bias * offset
    q = np.where(ok, loss, np.inf).argmin(-1) * 0.5
    q = np.where(ok.any(-1), q, ref)
    return fallback(q, ref)


def expected(cdf, duration):
    # Integrate the estimated survival curve starting at each side of the clip.
    t = np.arange(cdf.shape[2]) * 0.5
    mask = t < duration[:, None]
    l = 0.5 * np.sum((1 - cdf[:, 0]) * mask, axis=1)
    r = duration - 0.5 * np.sum(
        (1 - cdf[:, 1]) * ((t > 0) & (t <= duration[:, None])), axis=1
    )
    return np.column_stack((l, r))


def balance(scan, near, mean, high, amount):
    # A confident edge stays exactly where the scan placed it.
    adjust = prob(near, scan) < high
    return fallback(np.where(adjust, scan + amount * (mean - scan), scan), scan)


def tail_risk(cdf, duration, seconds):
    """Approximate the probability of an error beyond the baseline p95."""
    # Orient both CDFs in forward time. Extrapolate to 0 or 1 outside support.
    t = np.arange(cdf.shape[-1])[None, None, :]
    n = np.rint(duration * 2).astype(int)[:, None, None]
    f = cdf.copy()
    f[:, 1] = 1 - cdf[:, 1]
    f[:, 1, 0] = 0
    f = np.where(t >= n, 1.0, f)
    width = round(2 * seconds)
    left = f[:, :, np.maximum(0, t.ravel() - width)]
    right = f[:, :, np.minimum(f.shape[-1] - 1, t.ravel() + width)]
    return np.where(t < width, 0.0, left) + 1.0 - right


def predictions(p, near, cdf, duration, settings):
    risk = risks(cdf)
    result = {
        **p,
        "Gate": gate(p, near, settings["Gate"]),
        "Median": choose(risk, near, duration, p["Query"], 0, 0, 1e5),
        **{
            k: choose(risk, near, duration, p["Query"], *settings[k])
            for k in ("Local", "Scan")
        },
    }

    result["Balanced"] = balance(
        result["Scan"], near, expected(cdf, duration), *settings["Balanced"]
    )
    risk_weight, bonus, anchor = settings["Tail"]
    tail = tail_risk(cdf, duration, settings["tail_seconds"])
    result["Tail"] = choose(
        risk + risk_weight * tail, near, duration, p["Query"], bonus, anchor, 1e5
    )
    return result


def summarize(y, estimate):
    return metric(scores(y, estimate))


def tune():
    with np.load(OUT / "cal.npz") as z:
        p = {name: z[name] for name in BASE}
        near, cdf = z["near"], z["cdf"]
    with np.load(data.OUT / "char1.npz") as f:
        y, duration = f["y"], f["x"][:, 0]
    report = {k: summarize(y, p[k]) for k in BASE}
    print("baselines", report)
    reference = report["Query"]

    def utility(r):
        ok = (
            r["center"] >= reference["center"] - 1.5
            and r["iou50"] >= reference["iou50"] - 1.5
            and r["mean_ms"] <= reference["mean_ms"] * 1.04
            and r["p95_ms"] <= reference["p95_ms"] * 1.06
        )
        u = (
            r["both1000"]
            + 0.5 * r["both500"]
            + 0.10 * r["iou50"]
            + 0.05 * r["center"]
            - r["mean_ms"] / 1200
            - r["p95_ms"] / 4000
        )
        return ok, round(u, 6)

    risk = risks(cdf)
    out = {}
    grid = {
        "Gate": [0, 0.025, 0.05, 0.1, 0.15, 0.2],
        "Local": list(product([2, 5, 10, 20, 40], [0, 0.15, 0.4], [1, 2])),
        "Scan": list(product([0, 1, 2, 5, 10, 20, 40], [0, 0.1, 0.25, 0.5], [1e5])),
    }
    report["Median"] = summarize(y, choose(risk, near, duration, p["Query"], 0, 0, 1e5))
    for name, options in grid.items():

        def render(param, name=name):
            if name == "Gate":
                return gate(p, near, param)
            return choose(risk, near, duration, p["Query"], *param)

        trials = [(v, summarize(y, render(v))) for v in options]
        out[name], report[name] = max(trials, key=lambda r: utility(r[1]))
    scan = choose(risk, near, duration, p["Query"], *out["Scan"])
    mean = expected(cdf, duration)
    grid["Balanced"] = list(
        product([0.10, 0.15, 0.20, 0.25, 0.30, 0.4, 0.5], [0.25, 0.5, 0.75, 1.0])
    )

    def guard(r):
        safe = (
            r["mean_ms"] <= reference["mean_ms"]
            and r["p95_ms"] <= reference["p95_ms"]
            and r["center"] >= reference["center"]
            and r["iou50"] >= reference["iou50"]
        )
        return safe, utility(r)

    trials = [
        (v, summarize(y, balance(scan, near, mean, *v))) for v in grid["Balanced"]
    ]
    out["Balanced"], report["Balanced"] = max(trials, key=lambda r: guard(r[1]))
    out["tail_seconds"] = round(reference["p95_ms"] / 1000)
    tail = tail_risk(cdf, duration, out["tail_seconds"])
    grid["Tail"] = list(product([5, 15, 30, 60], [0, 3, 6], [0, 0.1]))
    trials = [
        (
            v,
            summarize(
                y,
                choose(risk + v[0] * tail, near, duration, p["Query"], v[1], v[2], 1e5),
            ),
        )
        for v in grid["Tail"]
    ]
    out["Tail"], report["Tail"] = max(trials, key=lambda r: guard(r[1]))
    selected = max(
        ["Query", "Gate", "Median", "Local", "Scan", "Balanced", "Tail"],
        key=lambda name: guard(report[name]),
    )
    probed = predictions(p, near, cdf, duration, out)
    assert all(summarize(y, r) == report[k] for k, r in probed.items())
    cut = float(np.median(prob(near, probed[selected])))
    print("threshold", cut)
    for k, r in report.items():
        print(k, out.get(k), utility(r), r)
    print("selected", selected)
    data.write(
        OUT / "selection.json",
        {
            "selected": selected,
            "settings": out,
            "uncertain_below": cut,
            "calibration": report,
            "grid_sizes": {k: len(v) for k, v in grid.items()},
        },
    )


if __name__ == "__main__":
    tune()
