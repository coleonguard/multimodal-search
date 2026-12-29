"""Check annotation sources and size the first retrieval experiment. Python 3.10+."""

import argparse
import csv
import hashlib
import io
import json
import statistics
from decimal import Decimal
from itertools import combinations
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
SOURCES = json.loads((HERE / "sources.json").read_text())


def read_file(folder, name, fetch):
    spec = SOURCES[name]
    path = folder / name
    cached = path.is_file()
    if cached:
        raw = path.read_bytes()
    elif fetch:
        with urlopen(spec["url"], timeout=90) as response:
            raw = response.read()
    else:
        raise FileNotFoundError(f"{path} missing. Use --download to fetch annotations.")
    if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
        raise ValueError(
            f"{name} checksum mismatch. Verify the release before using it."
        )
    if not cached:
        folder.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as dest:
            dest.write(raw)
    text = raw.decode("utf-8")
    if name.endswith(".jsonl"):
        return [json.loads(row) for row in text.splitlines() if row.strip()]
    if name.endswith(".csv"):
        return list(csv.DictReader(io.StringIO(text)))
    return json.loads(text)


def source(row):
    # The source ID itself can contain underscores.
    return row["vid"].rsplit("_", 2)[0]


def check_disjoint(groups):
    for a, b in combinations(groups, 2):
        if overlap := groups[a] & groups[b]:
            raise ValueError(f"{a} and {b} share {len(overlap)} source IDs")


def pilot(rows, limit=64):
    """Deterministic smoke set. Sample source videos before enumerating their clips."""

    def order(key):
        return hashlib.sha256(f"pilot-v1:{key}".encode()).digest()

    selected = set(sorted({source(r) for r in rows}, key=order)[:limit])
    return sorted((r for r in rows if source(r) in selected), key=lambda r: r["qid"])


def duration_stats(durations):
    """Each reference counts once. Bounds assume a seed center inside the reference."""
    if not durations or min(durations) <= 0:
        raise ValueError("Expected positive reference lengths")

    def pct(n):
        return round(100 * n / len(durations), 2)

    result = {
        "intervals": len(durations),
        "median_seconds": statistics.median(durations),
    }
    for width in (5, 21, 65):
        result[f"context_{width}s"] = {
            "any_in_event_center_pct": pct(sum(2 * d <= width for d in durations)),
            "ideal_center_pct": pct(sum(d <= width for d in durations)),
        }
    return result


def query_stats(groups):
    if not all(groups):
        raise ValueError("Use only positive queries for duration analysis")
    lengths = [end - start for group in groups for start, end in group]
    return {
        "queries": len(groups),
        "multiple": sum(len(group) > 1 for group in groups),
        "more_than_three": sum(len(group) > 3 for group in groups),
        "top3_max_instance_recall_pct": round(
            100 * sum(min(3, len(group)) for group in groups) / len(lengths), 2
        ),
        **duration_stats(lengths),
    }


def clock(timestamp):
    h, m, s = timestamp.split(":")
    return int(h) * 3600 + int(m) * 60 + Decimal(s)


def audit(files):
    qv = {k: files[f"qv.{k}.jsonl"] for k in ("train", "val", "test")}
    if any("relevant_windows" in r for r in qv["test"]):
        raise ValueError(
            "Use the unlabeled QVHighlights test release for ID checks only"
        )
    ids = {k: {source(r) for r in rows} for k, rows in qv.items()}
    check_disjoint(ids)
    selected = pilot(qv["train"])
    valid = qv["val"]
    positives = {r["qid"]: r for r in valid}
    vids = {r["vid"] for r in valid}
    report = {
        "qv_disjoint_source_counts": {k: len(v) for k, v in ids.items()},
        "pilot": {
            "sources": len({source(r) for r in selected}),
            "clips": len({r["vid"] for r in selected}),
            **query_stats([r["relevant_windows"] for r in selected]),
        },
        "qv_val": {
            "clips": len(vids),
            **query_stats([r["relevant_windows"] for r in valid]),
        },
    }
    for kind in ("id", "ood"):
        rows = files[f"qvhl_{kind}_neg_val.jsonl"]
        for r in rows:
            if r["vid"] not in vids or r["relevant_windows"] != [[0, 0]]:
                raise ValueError("Unexpected negative pair format")
            if kind == "id":
                match = positives[r["qid"]]
                if r["query"] != match["query"] or r["vid"] == match["vid"]:
                    raise ValueError(
                        "Expected a positive query paired with a different clip"
                    )
        report[f"negative_{kind}_pairs"] = len(rows)

    for label in ("charades", "activitynet", "qvhighlights"):
        clips = files[label + ".json"]
        groups = [
            [span]
            for v in clips.values()
            for _, span in zip(v["queries"], v["spans"], strict=True)
        ]
        report[label + "_timelens"] = {"clips": len(clips), **query_stats(groups)}
    report["qv_timelens_shared_clips"] = len(
        vids.intersection(files["qvhighlights.json"])
    )

    audio = files["castella.json"]
    check_disjoint(
        {
            "audio_train": {r["yid"] for r in files["castella.train.json"]},
            "audio_val": {r["yid"] for r in audio},
        }
    )
    report["castella_val"] = {
        "recordings": len(audio),
        "recordings_with_queries": sum(bool(r["moments"]) for r in audio),
        "declared_caption_count": sum(r["num_moments"] for r in audio),
        **query_stats([m["timestamps"] for r in audio for m in r["moments"]]),
    }
    actions = files["epic.val.csv"]
    report["epic_val"] = {
        "videos": len({r["video_id"] for r in actions}),
        "participants": len({r["participant_id"] for r in actions}),
        **duration_stats(
            [
                float(clock(r["stop_timestamp"]) - clock(r["start_timestamp"]))
                for r in actions
            ]
        ),
    }
    ranking = files["tvr.val.json"]
    graded = [r["relevant_moment"] for r in ranking]
    report["tvr_ranking_val"] = {
        "queries": len(graded),
        "judgments": sum(map(len, graded)),
        "queries_with_multiple_grade_3_or_4_videos": sum(
            len({m["video_name"] for m in row if m["relevance"] >= 3}) > 1
            for row in graded
        ),
        **duration_stats(
            [
                round(m["timestamp"][1] - m["timestamp"][0], 6)
                for row in graded
                for m in row
                if m["relevance"] > 0
            ]
        ),
    }
    return report, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download", action="store_true", help="Fetch missing annotations only"
    )
    parser.add_argument("--data", type=Path, default=HERE.parent / "data")
    parser.add_argument(
        "--pilot", type=Path, help="Write a local query and clip ID manifest"
    )
    args = parser.parse_args()
    report, selected = audit(
        {n: read_file(args.data, n, args.download) for n in SOURCES}
    )
    if args.pilot:
        args.pilot.parent.mkdir(parents=True, exist_ok=True)
        with args.pilot.open("w", encoding="utf-8") as out:
            for row in selected:
                out.write(json.dumps({"qid": row["qid"], "vid": row["vid"]}) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
