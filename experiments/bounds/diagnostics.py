"""Paired diagnostics for locked predictions. These do not select any parameters."""

from itertools import product

import numpy as np

from experiments.pilot import leakage, metrics, prepare

from . import multi
from .data import OUT, write
from .evaluate import bootstrap, deltas, load, performance
from .regression import metric, scores


def shared_hits():
    report = load(OUT / "language.json")
    names = ("M2", report["lock"]["chosen"])
    with np.load(OUT / "char0.npz") as d, np.load(OUT / "estimates.npz") as pred:
        a, b = [scores(d["y"], pred[k]) for k in names]
        who = d["who"]
    if any(
        metric(v) != report["by_subset"]["all"][name]
        for name, v in zip(names, (a, b), strict=True)
    ):
        raise ValueError("Expected locked predictions")
    out = {}
    for col, key in enumerate(("center", "iou50")):
        old, new = a[:, col].astype(bool), b[:, col].astype(bool)
        mask = old & new

        def gap(i, mask=mask):
            subset = i[mask[i]]
            return (performance(b[subset]) - performance(a[subset]))[2:]

        out[key] = {
            "both": int(mask.sum()),
            "gained": int((~old & new).sum()),
            "lost": int((old & ~new).sum()),
            "neither": int((~old & ~new).sum()),
            "common": {k: metric(v[mask]) for k, v in zip(names, (a, b), strict=True)},
            "paired_common": deltas(
                ["mean_ms", "p95_ms", "both1000_pp"],
                gap(np.arange(len(a))),
                [gap(i) for i in bootstrap(who)],
            ),
        }
    return out


def source_check():
    prior = prepare.splits()
    old = prior["pilot"] + prior["calibration"]
    new = multi.rows()
    with (
        np.load(prepare.RUN / "visual.npz") as z,
        np.load(multi.DIR / "visual.npz") as y,
    ):
        a, old_hashes = leakage.describe(old, z)
        b, new_hashes = leakage.describe(new, y)
    same = lambda xs: {r["query"].strip().casefold() for r in xs}
    sources = lambda xs: {multi.source(r) for r in xs}
    check = {
        "shared_sources": len(sources(old) & sources(new)),
        "shared_phrases": len(same(old) & same(new)),
        "max_prior_cosine": float((a @ b.T).max()),
        "max_identical_frames": max(
            len(s & t) for s, t in product(old_hashes, new_hashes)
        ),
    }
    if (
        check["shared_sources"]
        or check["shared_phrases"]
        or check["max_prior_cosine"] >= 0.98
        or check["max_identical_frames"] >= 10
    ):
        raise ValueError("Cross-split duplicate suspected")
    return check


def multiple():
    report = load(OUT / "multi.json")
    data = list(multi.examples("test"))
    pieces = []
    names = ("M2", report["lock"]["selected"])
    for name in names:
        config = report["lock"]["methods"][name]["config"]
        predictions = [multi.predict(d, name, config) for d in data]
        if multi.summarize(data, predictions)[0] != report["methods"][name]:
            raise ValueError("Expected locked predictions")
        per_query = [
            metrics.event_stats(p, d.gold)[0]
            for p, d in zip(predictions, data, strict=True)
        ]
        pieces.append(
            np.array(
                [
                    [
                        v[k]
                        for k in (
                            "events",
                            "predictions",
                            "matches",
                            "split_refs",
                            "merge_predictions",
                        )
                    ]
                    for v in per_query
                ]
            )
        )

    def rates(counts):
        g, p, tp, s, m = counts.sum(0)
        return np.array(
            [
                200 * tp / (g + p),
                100 * tp / g,
                100 * tp / p,
                100 * s / g,
                100 * m / g,
                100 * m / p,
                100 * (p - tp) / g,
            ]
        )

    def gap(i):
        return rates(pieces[1][i]) - rates(pieces[0][i])

    return deltas(
        [
            "f1_pp",
            "recall_pp",
            "precision_pp",
            "splits_per100_events",
            "merges_per100_events",
            "merges_per100_predictions",
            "extra_per100_events",
        ],
        gap(slice(None)),
        [
            gap(i)
            for i in bootstrap(np.array([d.source for d in data]), rep=5000, seed=29)
        ],
    )


if __name__ == "__main__":
    write(
        OUT / "diagnostics.json",
        {
            "charades": shared_hits(),
            "qv_overlap": source_check(),
            "qv_deltas": multiple(),
        },
    )
