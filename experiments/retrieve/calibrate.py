"""Grid select the score on calibration participants only and lock both experiments."""

import json
from itertools import product
from pathlib import Path

import numpy as np

from experiments.bounds import data, regression
from experiments.refine import corpus

from . import rank
from .panel import OUT

HERE = Path(__file__).parent


def checks():
    paths = [
        HERE / (name + ".py")
        for name in (
            "assets",
            "panel",
            "gemma",
            "bridge",
            "learned",
            "rank",
            "calibrate",
            "predict",
            "measure",
        )
    ]
    paths += [
        OUT / name
        for name in (
            "sample.json",
            "training.npz",
            "folds.json",
            "bridge.npz",
            "cal.npz",
            "fresh.npz",
        )
    ]
    paths += [data.OUT / f"char{k}.npz" for k in [1, 2]] + [corpus.OUT / "raw_test.txt"]
    paths += [
        Path("experiments") / folder / (name + ".py")
        for folder, names in [
            ("refine", ["corpus", "features", "score", "text"]),
            ("bounds", ["language", "evaluate", "regression"]),
            ("selector", ["evidence", "proposals", "reserve"]),
            ("pilot", ["methods"]),
        ]
        for name in names
    ]
    return {str(p): data.digest(p) for p in paths}


def load(file):
    with np.load(OUT / file) as z:
        return {k: z[k] for k in z.files}


def tune():
    cal = load("cal.npz")
    with np.load(data.OUT / "char1.npz") as z:
        np.testing.assert_array_equal(z["who"], cal["who"])
        y = z["y"]
    parts = [
        rank.terms(s[:d], 1, d, p)
        for s, d, p in zip(cal["sim"], cal["duration"], cal["prior"], strict=True)
    ]
    n = len(parts)
    starts = np.cumsum([0] + [len(p[0]) for p in parts])
    stacked = [np.concatenate(col) for col in zip(*parts, strict=True)]
    # Vectorized group argmax. Earlier (shorter) candidates win ties.
    spans = stacked[0]
    group = np.repeat(np.arange(n), np.diff(starts))
    idx = np.arange(len(spans))
    choices = {}
    for label, weights in [("visual", [0]), ("combined", [0.25, 0.5, 1.0, 1.5, 2.0])]:
        trials = []
        for alpha, contrast, penalty, weight in product(
            [0, 0.25, 0.5], [0, 0.25, 0.5], [0.25, 0.5, 1.0], weights
        ):
            cfg = {
                "alpha": alpha,
                "contrast": contrast,
                "penalty": penalty,
                "weight": weight,
                "use_query": label == "combined",
            }
            value = rank.formula(stacked, **cfg)
            mx = np.maximum.reduceat(value, starts[:-1])
            best = np.minimum.reduceat(
                np.where(value == mx[group], idx, len(idx)), starts[:-1]
            )
            measures = regression.metric(regression.scores(y, spans[best]))
            utility = (
                measures["center"]
                + 0.35 * measures["iou50"]
                + 0.2 * measures["both1000"]
                - measures["mean_ms"] / 180
                - measures["p95_ms"] / 550
            )
            trials.append((utility, cfg, measures))
        _, cfg, metrics = max(trials, key=lambda r: r[0])
        choices[label] = cfg
        choices[label + "_calibration"] = {"choices": len(trials), "metrics": metrics}
        print(label, cfg, metrics)
    data.write(OUT / "tuning.json", choices)


def freeze():
    plan = json.loads((OUT / "tuning.json").read_text())
    plan.update(
        sample=json.loads((OUT / "sample.json").read_text()),
        checks=checks(),
        gap=rank.GAP,
        widths=rank.WIDTHS,
        primary={"direct": ["Baseline", "MultiPrior"], "broad": ["IV5", "MultiPrior"]},
    )
    data.write(OUT / "lock.json", plan)


def verify():
    plan = json.loads((OUT / "lock.json").read_text())
    if plan["checks"] != checks():
        raise ValueError("Inputs or methods changed after freeze")
    return plan


if __name__ == "__main__":
    tune()
    freeze()
