"""Reserve eligible test queries by source before making predictions."""

import csv
import hashlib
import io
import os
import zipfile
from collections import Counter
from pathlib import Path

from experiments.bounds import data, language
from experiments.refine import corpus
from experiments.selector import reserve

OUT = Path("runs/retrieve")
CACHE = Path(os.getenv("RETRIEVE_CACHE", "data/retrieve"))
OUT.mkdir(exist_ok=True, parents=True)


def order(v):
    return hashlib.sha256(("retrieve-v1:" + v).encode()).digest()


def reserve_rows(fetch=False):
    prev, used = corpus.cohort(fetch)
    prev2, used2 = reserve.reserve(fetch)
    train = language.annotations(fetch)
    exclude = {corpus.phrase(r[2]) for r in train + used + used2}
    old = set(prev + prev2)
    with zipfile.ZipFile(data.checked("char.zip", fetch)) as z:
        meta = {
            r["id"]: (r["subject"], float(r["length"]))
            for r in csv.DictReader(
                io.StringIO(z.read("Charades/Charades_v1_test.csv").decode())
            )
        }
    rows = []
    for i, line in enumerate(
        corpus.asset("raw_test.txt", fetch).read_text().splitlines()
    ):
        m, q = line.split("##")
        v, a, b = m.split()
        if v in old or float(a) >= float(b) or corpus.phrase(q) in exclude:
            continue
        rows.append((v, meta[v][0], q.strip().casefold(), i))
    if {r[1] for r in train} & {r[1] for r in rows}:
        raise ValueError("Test participant in training or calibration")
    return rows, {v: d for v, (_, d) in meta.items()}, old


def subset(rows, dur):
    counts = Counter(r[0] for r in rows)
    chosen = []
    for a in sorted({r[1] for r in rows}, key=order):
        vs = {
            v
            for v, person, *_ in rows
            if a == person and counts[v] >= 2 and 12 <= dur[v] <= 28
        }
        if vs:
            chosen.append(min(vs, key=order))
    return chosen


def broad(rows, direct):
    ids = set(direct)
    for person in sorted({r[1] for r in rows}):
        group = {v for v, a, *_ in rows if a == person}
        ids.update(sorted(group, key=lambda v: (v not in direct, order(v)))[:20])
    return sorted(ids, key=lambda v: (v not in direct, order(v)))


if __name__ == "__main__":
    rows, dur, old = reserve_rows()
    ids = subset(rows, dur)
    print(len(rows), len({r[0] for r in rows}), len({r[1] for r in rows}))
    print(len(ids), sum(dur[v] for v in ids), sum(r[0] in ids for r in rows), ids)
