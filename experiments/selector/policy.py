"""Choose switch margins and one refinement on calibration participants only."""

import json

import numpy as np

from experiments.bounds import data, regression

from . import evidence
from .reserve import OUT

MODELS = ("Geometry", "Pool", "OrderedTree", "Shuffle", "Temporal", "Fusion")
ORDERED = ("OrderedTree", "Temporal", "Fusion")
MARGINS = (0.0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30)
REPAIRS = ("None", "Width", "Edges", "BackupWidth", "BackupEdges")


CAPS = (4, 8, 12, None)


def allowed(pairs, cap):
    if cap is None:
        return np.ones(len(pairs), dtype=bool)
    return np.abs(pairs[:, 1].mean(1) - pairs[:, 0].mean(1)) <= cap


def choose(pairs, advantage, threshold, cap=None):
    # Ties always keep Query. A switch must take both edges from one candidate.
    switch = (advantage > threshold) & allowed(pairs, cap)
    return np.where(switch[:, None], pairs[:, 1], pairs[:, 0]), switch


def adjustments(first, switch, raw, duration):
    arm = switch.astype(int)
    row = np.arange(len(first))
    center = first.mean(1)
    length = first[:, 1] - first[:, 0]
    target = raw["widths"][row, arm]
    half = 0.5 * (length + (target - length).clip(-3, 3))
    half = np.clip(half, 0.25, np.minimum(center, duration - center))
    width = np.column_stack([center - half, center + half])
    shifted = first + raw["offsets"][row, arm].clip(-1.5, 1.5)
    shifted = np.clip(shifted, 0, duration[:, None])
    good = shifted[:, 1] - shifted[:, 0] >= 0.5
    shifted = np.where(good[:, None], shifted, first)
    return {
        "None": first,
        "Width": width,
        "Edges": shifted,
        "BackupWidth": np.where(switch[:, None], width, first),
        "BackupEdges": np.where(switch[:, None], shifted, first),
    }


def value(stats):
    return (
        stats["center"]
        + 0.35 * stats["iou50"]
        + 0.2 * stats["both1000"]
        - stats["mean_ms"] / 180
        - stats["p95_ms"] / 550
    )


def within(stats, base):
    return (
        stats["mean_ms"] <= base["mean_ms"] * 1.02
        and stats["p95_ms"] <= base["p95_ms"] * 1.04
        and stats["iou50"] >= base["iou50"] - 2.0
    )


def measure(y, p):
    return regression.metric(regression.scores(y, p))


def tune(e, raw, y):
    base = measure(y, e.pairs[:, 0])
    alt = measure(y, e.pairs[:, 1])
    report = {}
    for name in MODELS:
        trials = []
        for cap in CAPS:
            for m in MARGINS:
                pred, switch = choose(e.pairs, raw[name], m, cap)
                if switch.mean() < 0.05:
                    continue
                for repair, edited in adjustments(
                    pred, switch, raw, e.duration
                ).items():
                    stats = measure(y, edited)
                    trials.append(
                        {
                            "threshold": m,
                            "cap_s": cap,
                            "repair": repair,
                            "switches": int(switch.sum()),
                            "in_guard": bool(within(stats, base)),
                            "value": round(float(value(stats)), 5),
                            "metrics": stats,
                        }
                    )
        report[name] = max(trials, key=lambda t: (t["in_guard"], t["value"]))
        report[name]["trials"] = len(trials)
    pick = max(ORDERED, key=lambda k: (report[k]["in_guard"], report[k]["value"]))
    chosen = report[pick]
    return {
        "Query": base,
        "Five": alt,
        "arms": report,
        "selected": pick,
        "cap_s": chosen["cap_s"],
        "threshold": chosen["threshold"],
        "repair": chosen["repair"],
        "calibration_beats_query": bool(
            chosen["in_guard"] and chosen["value"] > value(base)
        ),
    }


def apply(e, raw, plan):
    estimates = {"Query": e.pairs[:, 0], "Five": e.pairs[:, 1]}
    masks = {}
    for name in MODELS:
        # One common policy isolates the effect of a change in evidence.
        estimates[name], masks[name] = choose(
            e.pairs, raw[name], plan["threshold"], plan["cap_s"]
        )
    winner = plan["selected"]
    repairs = adjustments(estimates[winner], masks[winner], raw, e.duration)
    estimates.update({"Cut" + k: p for k, p in repairs.items() if k != "None"})
    estimates["Final"] = repairs[plan["repair"]]
    # Controls without a jump limit, without switching, and with the same
    # refinement after each comparison arm.
    far, mask = choose(e.pairs, raw[winner], plan["threshold"])
    estimates["Unlimited"] = far
    estimates["UnlimitedCut"] = adjustments(far, mask, raw, e.duration)[plan["repair"]]
    none = np.zeros(len(e.pairs), bool)
    base = adjustments(estimates["Query"], none, raw, e.duration)
    estimates["QueryEdges"] = base["Edges"]
    estimates["QueryWidth"] = base["Width"]
    for k in MODELS:
        estimates[k + "Refined"] = adjustments(estimates[k], masks[k], raw, e.duration)[
            plan["repair"]
        ]
    return estimates, masks[winner]


def main():
    cal = evidence.load("cal")
    with np.load(data.OUT / "char1.npz") as f, np.load(OUT / "raw_cal.npz") as raw:
        y = f["y"]
        result = tune(cal, raw, y)
        predictions, _ = apply(cal, raw, result)
        assert (
            measure(y, predictions["Final"])
            == result["arms"][result["selected"]]["metrics"]
        )
    data.write(OUT / "calibration.json", result)
    for key, pred in predictions.items():
        stats = measure(y, pred)
        print(
            key,
            json.dumps(
                [stats[k] for k in ("center", "iou50", "mean_ms", "p95_ms", "both1000")]
            ),
        )
    print(
        "Selected",
        result["selected"],
        result["cap_s"],
        result["threshold"],
        result["repair"],
        result["calibration_beats_query"],
    )


if __name__ == "__main__":
    main()
