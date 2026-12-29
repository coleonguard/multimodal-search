"""Evaluate reversible grouping separately from the quality of the underlying search."""

import json
from pathlib import Path

import numpy as np

from experiments.audit import source
from experiments.bounds import data, multi
from experiments.pilot import methods, metrics, run

from .corpus import OUT
from .reserve import DIR, rows


def group(hits, protect=1, threshold=0.25):
    """Retain the first k results. Keep every other hit and its rank in its best group."""
    groups = []
    for rank, h in enumerate(hits):
        overlaps = []
        for cluster in groups:
            p = cluster[0][1]
            overlap = max(0, min(h.end, p.end) - max(h.start, p.start))
            overlaps.append(overlap / min(h.end - h.start, p.end - p.start))
        if rank >= protect and max(overlaps, default=0) >= threshold:
            groups[int(np.argmax(overlaps))].append((rank, h))
        else:
            groups.append([(rank, h)])
    return groups


def expand(groups):
    return [
        hit
        for _, hit in sorted((pair for g in groups for pair in g), key=lambda p: p[0])
    ]


def visible(groups):
    return [g[0][1] for g in groups]


def payload(groups):
    """The first rank doubles as the expansion handle scoped to this query."""
    items = []
    for g in groups:
        rank, h = g[0]
        item = {
            "rank": rank + 1,
            "start_ms": int(h.start * 1000),
            "end_ms": int(h.end * 1000),
            "score": round(h.score, 4),
        }
        if len(g) > 1:
            item["alternates"] = len(g) - 1
        items.append(item)
    return json.dumps(items, separators=(",", ":"))


def examples():
    params = json.loads((Path(__file__).parents[1] / "pilot/lock.json").read_text())[
        "params"
    ]
    with np.load(DIR / "visual.npz") as z, np.load(DIR / "text.npz") as t:
        for r in rows():
            x, q = z[r["vid"]], t[str(r["qid"])]
            d = run.Example(
                r["qid"],
                source(r),
                r["relevant_windows"],
                x,
                q,
                x @ q,
                methods.windows(x, q),
            )
            yield d, run.predict(d, "M2", params)[0]


def main():
    pairs = list(examples())
    items, hits = zip(*pairs, strict=True)
    out = {
        "profile": run.scope(items),
        "duplicate_screen": json.loads((DIR / "check.json").read_text()),
        "methods": {},
    }
    reference = None
    for name, k in [("Flat", 10), ("Protect1", 1), ("Protect2", 2), ("Protect3", 3)]:
        groups = [group(h, protect=k) for h in hits]
        proposed = [visible(g) for g in groups]
        if any(
            expand(g) != h or v[:k] != h[:k]
            for g, v, h in zip(groups, proposed, hits, strict=True)
        ):
            raise AssertionError("Candidate loss or rank change")
        row, head = multi.summarize(items, proposed)
        cost = [len(payload(g).encode()) for g in groups]
        changed = [len(g) < len(h) for g, h in zip(groups, hits, strict=True)]
        row.update(
            changed_queries=sum(changed),
            total_bytes=sum(cost),
            mean_bytes=round(float(np.mean(cost)), 2),
            restored_lists=len(items),
        )
        if reference is None:
            reference = head
        else:
            row["paired"] = metrics.paired(items, reference, head)
        out["methods"][name] = row
        print(
            name,
            row["predictions"],
            row["matches"],
            row["multi_matches"],
            row["r3_50"],
            row["split_refs"],
            row["merge_predictions"],
            row["total_bytes"],
        )
    data.write(OUT / "repeats.json", out)


if __name__ == "__main__":
    main()
