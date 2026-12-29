"""Label-free cross-split duplicate diagnostics on the frozen sample."""

import hashlib
import json
from itertools import product

import numpy as np

from experiments.audit import source

from .prepare import RUN, splits, unit


def describe(rows, cache):
    clips = sorted({r["vid"] for r in rows})
    means = []
    signatures = []
    for v in clips:
        x = cache[v]
        means.append(x.mean(0))
        signatures.append({hashlib.sha256(f.tobytes()).digest() for f in x})
    return unit(np.stack(means)), signatures


def screen():
    rows = splits()
    c, p = rows["calibration"], rows["pilot"]
    with np.load(RUN / "visual.npz", allow_pickle=False) as cache:
        a, sa = describe(c, cache)
        b, sb = describe(p, cache)
    scores = a @ b.T
    shared = [len(s & t) for s, t in product(sa, sb)]

    flagged = (scores >= 0.98) | (np.array(shared).reshape(scores.shape) >= 10)
    videos = sorted({r["vid"] for r in c})
    removed = {videos[i].rsplit("_", 2)[0] for i in np.flatnonzero(flagged.any(axis=1))}
    retained = [source({"vid": v}) not in removed for v in videos]

    def keys(qs):
        return {r["query"].strip().casefold() for r in qs}

    report = {
        "clip_pairs": scores.size,
        "excluded_sources": len(removed),
        "excluded_queries": sum(source(r) in removed for r in c),
        "remaining_max_mean_cosine": round(float(scores[retained].max()), 6),
        "shared_query_strings": len(keys(c) & keys(p)),
        "max_mean_cosine": round(float(scores.max()), 6),
        "pairs_mean_cosine_ge_098": int((scores >= 0.98).sum()),
        "max_distinct_identical_frames": max(shared),
        "pairs_ge_10_identical_frames": sum(k >= 10 for k in shared),
    }
    return removed, report


if __name__ == "__main__":
    _, report = screen()
    (RUN / "overlap.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)
