"""Keep fixed-rate retrieval inputs separate from optional interleaved frames."""

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import GroupKFold

from experiments.bounds import data, language, regression

from .corpus import OUT, cohort, unit


@dataclass
class Batch:
    x: np.ndarray
    p: np.ndarray
    words: np.ndarray
    sim: np.ndarray
    motion: np.ndarray
    who: np.ndarray
    extra: list | None = None

    @property
    def duration(self):
        return self.x[:, 0]


def signals(frames, queries, width):
    sim = np.zeros((len(frames), width), np.float32)
    motion = np.zeros_like(sim)
    for i, (x, q) in enumerate(zip(frames, queries, strict=True)):
        sim[i, : len(x)] = x @ q
        motion[i, 1 : len(x)] = 1 - (x[1:] * x[:-1]).sum(1)
    return sim, motion


def cache():
    rows = language.annotations(False)
    q = language.texts(rows, False)
    visuals, hashes = language.visual(False)
    averages = unit(np.stack([x.mean(0) for x in visuals.values()]))
    np.savez(OUT / "seen.npz", means=averages, sha=np.array(list(hashes.values())))
    width = max(map(len, visuals.values()))
    for k in (2, 1, 0):
        with np.load(data.OUT / f"char{k}.npz") as z:
            ids = z["ids"]
            frames = [visuals[rows[i][0]] for i in ids]
            s, m = signals(frames, q[ids], width)
            np.savez(OUT / f"signals{k}.npz", words=q[ids], sim=s, motion=m)
            print(k, len(ids), width)


def cached(k):
    with np.load(data.OUT / f"char{k}.npz") as z, np.load(OUT / f"signals{k}.npz") as t:
        return Batch(z["x"], z["p"], t["words"], t["sim"], t["motion"], z["who"])


def screen():
    ids, rows = cohort()
    full = {}
    fingerprints = []
    for v in ids:
        with np.load(OUT / "frames4" / (v + ".npz")) as block:
            full[v] = block["x"]
            fingerprints.append(str(block["sha"]))
    with np.load(OUT / "seen.npz") as seen:
        prior = seen["means"]
        hashes = set(seen["sha"])
    means = unit(np.stack([x[1::2].mean(0) for x in full.values()]))
    sim = (means @ prior.T).max(1)
    duplicate = {
        v
        for v, c, h in zip(ids, sim, fingerprints, strict=True)
        if c >= 0.98 or h in hashes
    }
    accepted = [j for j, r in enumerate(rows) if r[0] not in duplicate]
    with np.load(OUT / "text.npz") as z:
        q = z["x"][accepted]
        check = z["check"]
    new = [rows[j] for j in accepted]
    frames = [full[r[0]][1::2] for r in new]
    design, proposals = zip(
        *(language.design(x, t) for x, t in zip(frames, q, strict=True)), strict=True
    )
    s, m = signals(frames, q, max(map(len, frames)))
    people = np.array([r[1] for r in new])
    details = {
        "reserved_videos": len(ids),
        "reserved_queries": len(rows),
        "screened_out_videos": len(duplicate),
        "max_train_cosine": float(sim.max()),
        "min_text_cosine": float(check.min()),
        "text_checks": len(check),
        "videos": len({r[0] for r in new}),
        "people": len(set(people)),
        "queries": len(new),
        "frames4": sum(len(x) for x in full.values()),
        "frames2": sum(len(x[1::2]) for x in full.values()),
    }
    print(details)
    data.write(OUT / "cohort.json", details)
    np.savez(OUT / "screen.npz", accepted=accepted, sha=fingerprints)
    return Batch(
        np.stack(design),
        np.stack(proposals),
        q,
        s,
        m,
        people,
        [full[r[0]][::2] for r in new],
    )


def priors(train, y, other):
    """Reuse the Query model's out-of-person text prior, with external queries."""
    relative = y / train.duration[:, None]
    grid = (np.arange(8) + 0.5) / 8
    target = np.column_stack(
        (
            relative,
            np.log(y[:, 1] - y[:, 0]),
            (relative[:, 0, None] <= grid) & (relative[:, 1, None] > grid),
        )
    )
    words = np.vstack([train.words, other.words]).astype(float)
    result = np.empty((len(words), target.shape[1]))
    folds = list(GroupKFold(5).split(y, groups=train.who))
    folds.append((np.arange(len(y)), np.arange(len(y), len(words))))
    for fit, test in folds:
        w = words[fit]
        a = target[fit]
        beta = np.linalg.solve(w.T @ w + np.eye(w.shape[1]), w.T @ (a - a.mean(0)))
        result[test] = words[test] @ beta + a.mean(0)
    return result[: len(y)], result[len(y) :]


def baseline(train, y, other, train_prior, prior):
    x = np.column_stack([train.x, train_prior])
    f = np.column_stack([other.x, prior])
    dur = other.duration
    half = np.median(y[:, 1] - y[:, 0]) / 2
    return {
        "5s": other.p[:, :2],
        "M2": other.p[:, 2:4],
        "Anchor": regression.project(
            other.p[:, :2].mean(1, keepdims=True) + [-half, half], dur
        ),
        "Query": regression.project(regression.fit(x, y, f, "absolute_error"), dur),
    }


if __name__ == "__main__":
    cache()
