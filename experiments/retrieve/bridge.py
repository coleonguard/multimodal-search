"""Fit a within-video CLIP text to InternVideo2 projection on fitting people only."""

import hashlib

import numpy as np

from experiments.bounds import data, language
from experiments.refine import features
from experiments.selector import evidence, reserve

from . import assets, panel


def unit(x):
    x = x.astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def accepted(vids, prior, read):
    """Greedy, deterministic near-duplicate screening. No label-dependent removals."""
    before, after = sorted(prior), list(vids)
    if set(before) & set(after) or len(after) != len(set(after)):
        raise ValueError("Unexpected source overlap")
    vectors, hashes = zip(*(read(v) for v in before + after), strict=True)
    n = len(before)
    means = unit(np.stack(vectors))
    sim = means[n:] @ means.T
    seen = set(hashes[:n])
    keep = []
    exact = 0
    for i, v in enumerate(after):
        h = hashes[n + i]
        if h in seen:
            exact += 1
            continue
        if (n and sim[i, :n].max() >= 0.98) or np.any(sim[i, keep] >= 0.98):
            continue
        seen.add(h)
        keep.append(n + i)
    return [after[i - n] for i in keep], {
        "reserved": len(vids),
        "excluded": len(vids) - len(keep),
        "exact_matches": exact,
        "max_similarity_to_prior": float(sim[:, :n].max()) if n else None,
    }


def read_fold(k, train):
    with np.load(data.OUT / f"char{k}.npz") as d:
        rows = [train[i] for i in d["ids"]]
        y = d["y"]
    return rows, y, features.cached(k).words


def learn(rows, y, words, iv):
    """Regularized cross-covariance of query and changes in visual content."""
    targets = []
    locations = []
    lengths = []
    for (v, *_), (a, b) in zip(rows, y, strict=True):
        x = unit(iv[v])
        t = np.arange(len(x))
        w = (np.minimum(t + 1, b) - np.maximum(t, a)).clip(0)
        if not w.sum():
            raise ValueError("Training moment outside available features")
        targets.append((w @ x) / w.sum() - x.mean(0))
        t = (np.arange(32) + 0.5) * len(x) / 32
        locations.append((t >= a) & (t < b))
        lengths.append(np.log(b - a))
    # All downstream queries use only these fitting-set statistics.
    T = np.column_stack([locations, lengths])
    w = words.astype(float)
    w0 = w.mean(0)
    w = w - w0
    P = np.linalg.solve(w.T @ w + np.eye(w.shape[1]), w.T)
    D = np.array(targets)
    D -= D.mean(0)
    out = {"w0": w0, "beta": P @ D, "prior": P @ (T - T.mean(0)), "bias": T.mean(0)}
    return out


def project(model, words):
    w = words - model["w0"]
    return unit(w @ model["beta"]), w @ model["prior"] + model["bias"]


def prepare():
    rows, dur, old = panel.reserve_rows()
    train = language.annotations(False)
    direct = panel.subset(rows, dur)
    ids = panel.broad(rows, direct)
    iv = assets.load()

    def read(v):
        return unit(iv[v]).mean(0), hashlib.sha256(iv[v].tobytes()).digest()

    fresh, info = accepted(ids, {r[0] for r in train} | old, read)
    keep = set(fresh)
    new = [r for r in rows if r[0] in keep]
    print(
        "broad",
        info,
        "remaining queries",
        len(new),
        "paired clips",
        len(keep & set(direct)),
    )
    fit, y, x = read_fold(2, train)
    cal, _truth, cx = read_fold(1, train)
    sets = [{r[1] for r in block} for block in (fit, cal, new)]
    if sum(map(len, sets)) != len(set.union(*sets)):
        raise ValueError("Participant overlap")
    model = learn(fit, y, x, iv)
    np.savez(panel.OUT / "bridge.npz", **model)
    for name, block, words in [("cal", cal, cx), ("fresh", new, None)]:
        vids = [r[0] for r in block]
        if words is None:
            words = evidence.query_vectors(block)
        q, prior = project(model, words)
        lens = np.array([len(iv[v]) for v in vids])
        sim = np.zeros((len(vids), max(lens)), np.float32)
        # Store visual curves, pooled-vector cosine controls and metadata without references.
        pooled = np.full_like(sim, -np.inf)
        for i, v in enumerate(vids):
            x = unit(iv[v])
            sim[i, : len(x)] = x @ q[i]
            count = min(len(x), 5)
            cs = np.vstack([np.zeros(768), x.astype(float).cumsum(0)])
            dots = unit(cs[count:] - cs[:-count]) @ q[i]
            pooled[i, : len(dots)] = dots
        np.savez(
            panel.OUT / f"{name}.npz",
            q=q,
            prior=prior,
            sim=sim,
            pooled=pooled,
            duration=lens,
            words=words,
            vid=vids,
            who=[r[1] for r in block],
            line=[r[3] for r in block] if name == "fresh" else np.arange(len(block)),
        )
        print(name, len(block), "queries", len(set(vids)), "videos")
    info.update(reserve.fingerprint(fresh, new))
    info["max_clock_gap_s"] = round(max(abs(len(iv[v]) - dur[v]) for v in fresh), 3)
    info["reserved_queries"] = sum(r[0] in ids for r in rows)
    info["reserved_direct"] = len(direct)
    info["reserved_direct_queries"] = sum(r[0] in direct for r in rows)
    info["still_unused_videos"] = len({r[0] for r in rows} - set(ids))
    data.write(panel.OUT / "sample.json", info)
    print(info)


if __name__ == "__main__":
    prepare()
