"""Post-run serialization experiment. All encodings use identical public score precision."""

import json
from collections import defaultdict

from experiments.bounds import data
from prod.intervals import Hit, link_overlaps, pack, unpack

from .corpus import OUT
from .groups import examples, group, payload

SCHEMA = "Ranked hits are [start_ms,end_ms,score] with optional fourth field linking to an earlier 1-based rank. Keep all occurrences."


def encodings(hits):
    raw = payload(group(hits, 10))
    ranked = json.loads(raw)
    grouped = group(hits, 1)
    parent = {rank: g[0][0] + 1 for g in grouped for rank, _ in g[1:]}
    rows = [Hit(h["start_ms"], h["end_ms"], h["score"]) for h in ranked]
    linked = [
        Hit(h.start_ms, h.end_ms, h.score, parent.get(i)) for i, h in enumerate(rows)
    ]
    if link_overlaps(rows) != linked:
        raise ValueError("Worker grouping differs from the experiment")
    plain = pack(rows)
    annotated = pack(linked)
    if unpack(plain) != rows or unpack(annotated) != linked:
        raise ValueError("Codec changed a result")
    return {
        "objects": raw,
        "grouped_heads": payload(grouped),
        "compact": plain,
        "compact_linked": annotated,
    }


def main():
    import tiktoken

    tokenizer = tiktoken.get_encoding("o200k_base")
    costs = defaultdict(lambda: {"bytes": 0, "tokens": 0})
    n = total = 0
    for _, hits in examples():
        n += 1
        total += len(hits)
        for k, s in encodings(hits).items():
            costs[k]["bytes"] += len(s.encode())
            costs[k]["tokens"] += len(tokenizer.encode_ordinary(s))
    report = {
        "queries": n,
        "hits": total,
        "tokenizer": tokenizer.name,
        "once_per_session_schema_tokens": len(tokenizer.encode_ordinary(SCHEMA)),
        "methods": costs,
    }
    for v in costs.values():
        v["per_query"] = round(v["tokens"] / n, 2)
        v["reduction_pct"] = round(
            (1 - v["tokens"] / costs["objects"]["tokens"]) * 100, 2
        )
    if (
        costs["objects"]["bytes"]
        != json.loads((OUT / "repeats.json").read_text())["methods"]["Flat"][
            "total_bytes"
        ]
    ):
        raise AssertionError("Payload mismatch")
    print(report)
    data.write(OUT / "compact.json", report)


if __name__ == "__main__":
    main()
