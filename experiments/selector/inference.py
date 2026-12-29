"""Fit on cross-fitted pairs. Lock the comparison before evaluating new clips."""

import json
import sys
import time
from pathlib import Path

import numpy as np

from experiments.bounds import data
from experiments.refine import corpus

from . import evidence, models, policy, reserve
from .reserve import OUT

PANELS = ("fresh", "previous", "replay")


def fit():
    train = evidence.load("fit")
    with np.load(data.OUT / "char2.npz") as f:
        y = f["y"]
    return models.Rankers(train, y)


def calibrate():
    bank = fit()
    sample = evidence.load("cal")
    np.savez(OUT / "raw_cal.npz", **bank.predict(sample))
    policy.main()


def record():
    root = Path("experiments/selector")
    files = [
        root / f"{name}.py"
        for name in (
            "reserve",
            "evidence",
            "proposals",
            "models",
            "inference",
            "policy",
        )
    ]
    files += [
        OUT / name
        for name in (
            "axes.npy",
            "evidence_fit.npz",
            "evidence_cal.npz",
            "raw_cal.npz",
            "calibration.json",
            "reservation.json",
            "folds.json",
            "fit.npz",
            "cal.npz",
        )
    ]
    files += [data.OUT / f"char{k}.npz" for k in (2, 1)]
    files += [corpus.OUT / name for name in ("raw_test.txt", "seen.npz")]
    files += [
        Path("experiments") / name
        for name in (
            "refine/corpus.py",
            "refine/features.py",
            "refine/text.py",
            "bounds/regression.py",
            "bounds/language.py",
            "pilot/methods.py",
        )
    ]
    return {
        "reservation": json.loads((OUT / "reservation.json").read_text()),
        "fit_folds": json.loads((OUT / "folds.json").read_text()),
        "calibration": json.loads((OUT / "calibration.json").read_text()),
        "checks": {p.as_posix(): data.digest(p) for p in files},
    }


def freeze():
    lock = record()
    if lock["reservation"] != reserve.fingerprint(*reserve.reserve()):
        raise ValueError("Reservation changed")
    c = lock["calibration"]
    print("Locking", c["selected"], c["cap_s"], c["threshold"], c["repair"], flush=True)
    data.write(OUT / "lock.json", lock)


def load_lock():
    lock = json.loads((OUT / "lock.json").read_text())
    if record() != lock:
        raise ValueError("Locked model or input changed")
    return lock


def latency(bank, sample, plan, expected):
    # Compare one-request execution against the batched comparison path.
    requests = [
        evidence.Evidence(**{k: v[i : i + 1] for k, v in vars(sample).items()})
        for i in range(len(sample.pairs))
    ]
    for request in requests[:16]:
        bank.select_one(request, plan)
    times = []
    for _ in range(3):
        for i, request in enumerate(requests):
            start = time.perf_counter_ns()
            result = bank.select_one(request, plan)
            times.append((time.perf_counter_ns() - start) / 1e6)
            np.testing.assert_allclose(result, expected[i], atol=1e-6, rtol=0)
    report = {
        "measure": "prepared request to selected interval, warm CPU, one thread",
        "calls": len(times),
        "median_ms": round(float(np.median(times)), 4),
        "p95_ms": round(float(np.percentile(times, 95)), 4),
        "mean_ms": round(float(np.mean(times)), 4),
    }
    print(report, flush=True)
    data.write(OUT / "latency.json", report)


def validate(pred, duration):
    for k, p in pred.items():
        if not (
            np.isfinite(p).all()
            and (p[:, 0] >= -1e-7).all()
            and (p[:, 1] <= duration + 1e-7).all()
            and ((p[:, 1] - p[:, 0]) >= 0.5 - 1e-7).all()
        ):
            raise ValueError("Invalid predictions for " + k)


def predict(wait=False):
    plan = load_lock()["calibration"]
    bank = fit()
    cal = evidence.load("cal")
    check = bank.predict(cal)
    with np.load(OUT / "raw_cal.npz") as locked:
        for k, v in check.items():
            np.testing.assert_allclose(v, locked[k], rtol=0, atol=1e-6)
    with np.load(data.OUT / "char1.npz") as f:
        if policy.tune(cal, check, f["y"]) != plan:
            raise ValueError("Calibration failed to reproduce")
    print("All calibration scores and decisions reproduced", flush=True)
    train_ids = set(evidence.load("fit").who) | set(cal.who)
    paths = []
    for panel in ("previous", "replay", "fresh"):
        if panel == "fresh":
            if wait:
                vids, _ = reserve.reserve()
                for _ in range(1800):
                    if all((reserve.FRAMES / f"{v}.npz").exists() for v in vids):
                        break
                    time.sleep(2)
                else:
                    raise TimeoutError("Incomplete sample")
            evidence.fresh_panel()
            paths += [OUT / "accepted.npy", OUT / "cohort.json"]
        sample = evidence.load(panel)
        if train_ids & set(sample.who):
            raise ValueError("Fitting or calibration leakage")
        output = bank.predict(sample)
        pred, switch = policy.apply(sample, output, plan)
        validate(pred, sample.duration)
        path = OUT / f"pred_{panel}.npz"
        np.savez(path, **pred)
        meta = OUT / f"meta_{panel}.npz"
        np.savez(
            meta,
            switch=switch,
            advantage=output[plan["selected"]],
            eligible=policy.allowed(sample.pairs, plan["cap_s"]),
        )
        paths += [path, meta, OUT / f"evidence_{panel}.npz"]
        print(panel, len(switch), "predicted", flush=True)
        if panel == "fresh":
            latency(bank, sample, plan, pred["Final"])
    load_lock()
    data.write(OUT / "predictions.json", {p.name: data.digest(p) for p in paths})


if __name__ == "__main__":
    {
        "calibrate": calibrate,
        "freeze": freeze,
        "predict": predict,
        "predict-wait": lambda: predict(True),
    }[sys.argv[1]]()
