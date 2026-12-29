"""Reserve a third batch of QVHighlights sources for reversible result grouping."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from experiments import audit
from experiments.bounds import data, fresh
from experiments.pilot import leakage, prepare

from .corpus import OUT

DIR = OUT / "groups"


def previous(download=False):
    old = prepare.splits(download)
    return old["pilot"] + old["calibration"], fresh.rows(download)


def rows(download=False):
    first, second = previous(download)
    used = first + second
    sources = {audit.source(r) for r in used}
    keys = {r["query"].strip().casefold() for r in used}
    pool = audit.read_file(Path("data"), "qv.train.jsonl", download)
    candidates = [
        r
        for r in pool
        if audit.source(r) not in sources and r["query"].strip().casefold() not in keys
    ]
    return audit.pilot(candidates, 64)


def check(groups):
    prior = previous()
    with np.load(DIR / "visual.npz") as z:
        if any(
            r["vid"] not in z or not 0 <= r["duration"] - len(z[r["vid"]]) <= 1
            for r in groups
        ):
            raise ValueError("Check held-out clip availability before evaluating")
        held, fh = leakage.describe(groups, z)
    report = []
    for old, folder in zip(prior, (prepare.RUN, fresh.DIR), strict=True):
        with np.load(folder / "visual.npz") as z:
            origin, fo = leakage.describe(old, z)
        max_sim = float((origin @ held.T).max())
        shared = max(len(a & b) for a, b in product(fo, fh))
        if max_sim >= 0.98 or shared >= 10:
            raise ValueError("Review potential duplicate")
        report.append({"max_cosine": max_sim, "max_shared_frames": shared})
    data.write(DIR / "check.json", report)
    print(report)


def main(folder, fetch):
    chosen = rows(fetch)
    print("fresh", len(chosen), len({audit.source(r) for r in chosen}))
    DIR.mkdir(exist_ok=True)
    saved = prepare.RUN

    def get(k):
        return prepare.asset(folder, k, fetch)

    try:
        prepare.RUN = DIR
        prepare.frames({"new": chosen}, get("sig.tar"))
    finally:
        prepare.RUN = saved
    check(chosen)
    try:
        prepare.RUN = DIR
        prepare.text(chosen, get("tokenizer.json"), get("text_fp16.onnx"))
    finally:
        prepare.RUN = saved


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--assets", type=Path, default=Path("data/siglip2"))
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    main(args.assets, args.download)
