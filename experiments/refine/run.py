"""Freeze the ranking and read policies, then predict without opening evaluation targets."""

import json
import sys
import time
from pathlib import Path

import numpy as np

from experiments.bounds import data

from . import edges, features, local, policy
from .corpus import OUT, cohort

HERE = Path(__file__).parent


def inputs():
    paths = [
        HERE / (name + ".py")
        for name in (
            "corpus",
            "text",
            "features",
            "edges",
            "policy",
            "local",
            "run",
            "reserve",
            "groups",
        )
    ]
    paths += [data.OUT / f"char{k}.npz" for k in (2, 1, 0)]
    paths += [OUT / f"signals{k}.npz" for k in (2, 1, 0)]
    paths += [
        OUT / name
        for name in (
            "text.npz",
            "raw_test.txt",
            "selection.json",
            "cal.npz",
            "seen.npz",
        )
    ]
    paths += [OUT / "groups" / name for name in ("check.json", "availability.json")]
    return {str(p): data.digest(p) for p in paths}


def freeze():
    plan = json.loads((OUT / "selection.json").read_text())
    ids, rows = cohort()
    plan["sample"] = {
        "videos": len(ids),
        "people": len({r[1] for r in rows}),
        "queries": len(rows),
    }
    plan["read"] = {
        "radius_s": local.RADIUS,
        "cost_per_s": local.PENALTY,
        "min_gain": local.MIN_GAIN,
    }
    plan["checks"] = inputs()
    data.write(OUT / "lock.json", plan)
    print(plan["sample"], plan["selected"], plan["settings"], plan["uncertain_below"])


def save(name, pred, duration, **extra):
    for k, p in pred.items():
        if not (
            np.isfinite(p).all()
            and (p[:, 0] >= 0).all()
            and (p[:, 1] <= duration).all()
            and (p[:, 1] - p[:, 0] >= 0.5 - 1e-9).all()
        ):
            raise ValueError("Invalid proposal " + k)
    np.savez(OUT / (name + ".npz"), **pred)
    np.savez(OUT / (name + "_metadata.npz"), duration=duration, **extra)
    print(name, len(duration), "predictions written", flush=True)


def predict(wait_for_frames=False):
    plan = json.loads((OUT / "lock.json").read_text())
    if inputs() != plan["checks"]:
        raise ValueError("Inputs changed after freeze")
    a = features.cached(2)
    b = features.cached(1)
    with np.load(data.OUT / "char2.npz") as f:
        y = f["y"]
    prior, cp = features.priors(a, y, b)
    models = edges.train(a, prior, y)
    with np.load(OUT / "cal.npz") as cal:
        near, cdf = edges.score(models, b, cp)
        if not (np.array_equal(near, cal["near"]) and np.array_equal(cdf, cal["cdf"])):
            raise ValueError("Calibration did not reproduce")
    print("calibration reproduced", flush=True)

    def proposals(batch):
        _, op = features.priors(a, y, batch)
        p = features.baseline(a, y, batch, prior, op)
        near, cdf = edges.score(models, batch, op)
        return (
            policy.predictions(p, near, cdf, batch.duration, plan["settings"]),
            near,
            op,
        )

    prev = features.cached(0)
    p, near, _ = proposals(prev)
    with np.load(data.OUT / "estimates.npz") as old:
        for k in policy.BASE:
            np.testing.assert_allclose(p[k], old[k], atol=1e-7)
    save(
        "replay",
        p,
        prev.duration,
        who=prev.who,
        confidence=policy.prob(near, p[plan["selected"]]),
    )
    if wait_for_frames:
        ids, _ = cohort()
        for _ in range(1800):
            if all((OUT / "frames4" / (v + ".npz")).exists() for v in ids):
                break
            time.sleep(2)
        else:
            raise TimeoutError("Missing frame features after one hour")
    fresh = features.screen()
    if any(set(fresh.who) & set(other.who) for other in (a, b, prev)):
        raise ValueError("Participant overlap")
    p, near, op = proposals(fresh)
    changes, reads, weak, confidence = local.refine(
        models[0], fresh, op, near, p[plan["selected"]], plan["uncertain_below"]
    )
    save(
        "test",
        {**p, **changes},
        fresh.duration,
        who=fresh.who,
        reads=reads,
        weak=weak,
        confidence=confidence,
    )
    files = [
        OUT / (name + ".npz")
        for name in ("test", "replay", "screen", "test_metadata", "replay_metadata")
    ]
    data.write(OUT / "predictions.json", {f.name: data.digest(f) for f in files})


if __name__ == "__main__":
    {"freeze": freeze, "predict": predict, "predict-wait": lambda: predict(True)}[
        sys.argv[1]
    ]()
