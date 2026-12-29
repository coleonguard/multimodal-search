"""Post-run checks and descriptive failure counts from the frozen predictions."""

import itertools
import json
from collections import Counter

from .prepare import RUN, sha, splits
from .run import LOCK, save


def iou(p, g):
    a, b = p["start"], p["end"]
    l, r = g
    return max(0, min(b, r) - max(a, l)) / (max(b, r) - min(a, l))


def main():
    summary = json.loads((RUN / "results.json").read_text())
    if sha(LOCK) != summary["lock_sha256"]:
        raise ValueError("Mismatched calibration lock")
    pilot = splits()["pilot"]
    pred = {}
    with (RUN / "pilot_predictions.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            key = row["arm"], row["qid"]
            if key in pred:
                raise ValueError("Duplicate prediction list")
            pred[key] = row["pred"]
    counts = Counter(first_correct_at_4_to_10=0)
    rates = Counter()
    methods = summary["comparison"]
    for row in pilot:
        q = row["qid"]
        truth = row["relevant_windows"]

        def any_hit(arm, k, threshold, q=q, truth=truth):
            return any(iou(p, g) >= threshold for p in pred[arm, q][:k] for g in truth)

        def any_center(k, q=q, truth=truth):
            return any(
                l <= (p["start"] + p["end"]) / 2 < r
                for p in pred["B0", q][:k]
                for l, r in truth
            )

        for arm in methods:
            items = pred[arm, q]
            if (
                len(items) > 10
                or any(not 0 <= p["start"] < p["end"] <= row["duration"] for p in items)
                or any(a["score"] < b["score"] for a, b in itertools.pairwise(items))
            ):
                raise ValueError("Invalid candidate list")
            for k in (1, 3):
                for t in (50, 70):
                    rates[arm, f"r{k}_{t}"] += any_hit(arm, k, t / 100)
        for k in (1, 3, 10):
            counts[f"seed_center_top{k}"] += any_center(k)
        counts["possible_with_any_5s_window"] += any(
            2.5 <= r - l <= 10 for l, r in truth
        )
        winner = summary["chosen"]
        if any_hit(winner, 1, 0.5):
            counts["first_correct"] += 1
        elif any_hit(winner, 3, 0.5):
            counts["first_correct_at_2_or_3"] += 1
        elif any_hit(winner, 10, 0.5):
            counts["first_correct_at_4_to_10"] += 1
        elif any_center(10):
            counts["none_correct_despite_top10_center"] += 1
        else:
            counts["none_correct_no_top10_center"] += 1
    for (arm, m), v in rates.items():
        if round(100 * v / len(pilot), 2) != methods[arm][m]:
            raise ValueError(f"Recall mismatch in {arm} {m}")
    report = {"queries": len(pilot), "verified_recall_cells": len(rates), **counts}
    print(report)
    save(RUN / "diagnostic.json", report)


if __name__ == "__main__":
    main()
