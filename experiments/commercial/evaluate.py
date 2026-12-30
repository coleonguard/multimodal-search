"""Compare frozen profiles through the production API. Never called by training."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from prod import ranking
from prod.search import VideoIndex

from . import data
from .train import OUT, TEST, iou, person, queries, summary, write

PROFILES = {
    "fixed": {},
    "research": {"profile": "research"},
    "commercial": {"profile": "commercial"},
}


def evaluate(cases):
    results = defaultdict(list)
    for index, query, ref in cases:
        for name, kwargs in PROFILES.items():
            hits = index.search(query, **kwargs)["matches"]
            spans = np.array([[h["start_ms"], h["end_ms"]] for h in hits]) / 1000
            centers = spans.mean(1)
            correct = (centers >= ref[0]) & (centers < ref[1])
            results[name].append(
                (
                    correct[0],
                    correct.any(),
                    iou(*spans[0], ref),
                    *np.abs(spans[0] - ref),
                )
            )
    metrics = {}
    for name, rows in results.items():
        x = np.array(rows)
        errors = 1000 * x[:, 3:]
        metrics[name] = {
            "queries": len(x),
            "top1": int(x[:, 0].sum()),
            "top3": int(x[:, 1].sum()),
            "span50": int((x[:, 2] >= 0.5).sum()),
            "mean_iou": round(float(x[:, 2].mean()), 6),
            "mean_ms": round(float(errors.mean()), 1),
            "p95_ms": round(float(np.percentile(errors, 95)), 1),
            "both_1s": int((errors.max(axis=1) <= 1000).sum()),
        }
    return metrics, results


def paired_intervals(samples, results):
    """Resample whole participants, keeping the same queries for both profiles."""
    people = np.array([person(row[0]) for row in samples])
    groups = [np.flatnonzero(people == p) for p in TEST]
    if not all(len(group) for group in groups):
        raise ValueError("Unrepresented test subject")

    def measures(x):
        errors = 1000 * x[:, 3:]
        return np.array(
            [
                x[:, 1].mean() * 100,
                (x[:, 2] >= 0.5).mean() * 100,
                x[:, 2].mean(),
                errors.mean(),
                np.percentile(errors, 95),
                (errors.max(axis=1) <= 1000).mean() * 100,
            ]
        )

    a, b = (np.array(results[name]) for name in ("commercial", "research"))
    draws = np.random.default_rng(710).integers(len(groups), size=(2000, len(groups)))
    diffs = []
    for draw in draws:
        rows = np.concatenate([groups[i] for i in draw])
        diffs.append(measures(a[rows]) - measures(b[rows]))
    keys = ["top3_pp", "span50_pp", "mean_iou", "mean_ms", "p95_ms", "both_1s_pp"]
    return {
        key: {"change": round(float(diff), 5), "ci_95": bounds.round(5).tolist()}
        for key, diff, bounds in zip(
            keys,
            measures(a) - measures(b),
            np.percentile(diffs, [2.5, 97.5], axis=0).T,
            strict=True,
        )
    }


def holdout():
    frozen = json.loads(Path(__file__).with_name("fit.json").read_text())
    if (
        frozen["sha256"] != ranking.DIGESTS["commercial"]
        or data.digest(OUT / "multi.json") != frozen["sha256"]
        or data.digest(OUT / "queries.npz") != frozen["queries_sha256"]
    ):
        raise ValueError("Reproduce the frozen fit before testing")
    with np.load(OUT / "queries.npz", allow_pickle=False) as proto:
        bank = {label: {None: v} for label, v in proto.items()}
    clips, dropped = data.breakfast(TEST)
    samples = list(queries(clips, bank))

    def cases():
        previous = None
        for name, frames, duration, query, ref in samples:
            if name != previous:
                index = VideoIndex(
                    frames,
                    asset_id=name,
                    asset_version=1,
                    duration_ms=round(duration * 1000),
                )
                previous = name
            yield index, query, ref

    metrics, results = evaluate(cases())
    return {
        "sha256": frozen["sha256"],
        "test": summary(clips, samples),
        "excluded": dropped,
        "profiles": metrics,
        "commercial_minus_research": paired_intervals(samples, results),
    }


def smoke(models):
    from prod.encoder import Gemma

    data.verify(data.FINEART, data.SMOKE)
    key, times, labels = next(data.subtasks("file-000.parquet"))
    if key != 0:
        raise ValueError("Expected the reserved episode")
    model = Gemma(models, threads=4)
    source = data.DATA / "file-000.mp4"
    index = model.index(source, asset_id="fineart-0", asset_version=1)
    if abs(index.duration_ms - 1000 * times[-1]) > 100:
        raise ValueError("Unexpected input duration")
    cases = (
        (index, model.text(row["content"]), times[i : i + 2])
        for i, row in enumerate(labels)
    )
    return {
        "episode": key,
        "encoder": index.encoder,
        "duration_ms": index.duration_ms,
        "profiles": evaluate(cases)[0],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke",
        type=Path,
        metavar="MODEL_DIR",
        help="Only run the video/text example",
    )
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        result = smoke(args.smoke)
        write(OUT / "smoke.json", result)
    else:
        result = holdout()
        write(OUT / "results.json", result)
    print(json.dumps(result, indent=2))
