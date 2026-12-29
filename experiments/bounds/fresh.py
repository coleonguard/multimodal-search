"""Independent multi-moment check. QVHighlights is used for structure only."""

import argparse
from pathlib import Path

import numpy as np

from experiments import audit
from experiments.pilot import leakage, prepare

from .data import OUT, write

DIR = OUT / "qv"


def rows(download=False):
    old = prepare.splits(download)
    used = old["pilot"] + old["calibration"]
    sources = {audit.source(r) for r in used}
    keys = {r["query"].strip().casefold() for r in used}
    full = audit.read_file(Path("data"), "qv.train.jsonl", download)
    eligible = [
        r
        for r in full
        if audit.source(r) not in sources and r["query"].strip().casefold() not in keys
    ]
    return audit.pilot(eligible, 64)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--assets", type=Path, default=Path("data/siglip2"))
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    fresh = rows(args.download)
    DIR.mkdir(exist_ok=True, parents=True)
    print("reserved", len(fresh), len({audit.source(r) for r in fresh}), flush=True)
    original = prepare.RUN
    prepare.RUN = DIR

    def get(name):
        return prepare.asset(args.assets, name, args.download)

    prepare.frames({"new": fresh}, get("sig.tar"))
    with np.load(DIR / "visual.npz") as z:
        if any(r["vid"] not in z for r in fresh):
            raise ValueError("Missing held-out clip")
        new, _ = leakage.describe(fresh, z)
    old = prepare.splits()
    with np.load(original / "visual.npz") as z:
        seen, _ = leakage.describe(old["pilot"] + old["calibration"], z)
        cal, _ = leakage.describe(old["calibration"], z)
    sim = cal @ new.T
    remove = [
        sorted({r["vid"] for r in old["calibration"]})[i]
        for i in np.flatnonzero((sim >= 0.98).any(1))
    ]
    write(
        DIR / "screen.json",
        {
            "max_prior_cosine": float((seen @ new.T).max()),
            "calibration_conflicts": remove,
        },
    )
    print("overlap", float((seen @ new.T).max()), len(remove), flush=True)
    prepare.text(fresh, get("tokenizer.json"), get("text_fp16.onnx"))
    prepare.RUN = original


if __name__ == "__main__":
    main()
