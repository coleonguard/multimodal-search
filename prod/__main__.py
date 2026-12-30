"""Run from the directory containing prod. Status goes to stderr on errors."""

import argparse
import json
import subprocess
from pathlib import Path

from . import models


def main():
    parser = argparse.ArgumentParser(
        description="Index a video once and search its local vectors."
    )
    sub = parser.add_subparsers(dest="action", required=True)
    install = sub.add_parser("models", help="Download and verify the pinned ONNX files")
    index = sub.add_parser("index", help="Encode one local video to an NPZ index")
    search = sub.add_parser("search", help="Rank previews for a text query")
    for cmd in (install, index, search):
        cmd.add_argument(
            "--models", type=Path, default=models.DEFAULT, help="Local model directory"
        )
    index.add_argument("video", type=Path)
    index.add_argument("output", type=Path)
    index.add_argument("--asset-id", required=True)
    index.add_argument("--asset-version", required=True, type=int)
    index.add_argument(
        "--duration-ms",
        type=int,
        help="Trim the last sample to the known source duration",
    )
    search.add_argument("index", type=Path)
    search.add_argument("query")
    search.add_argument(
        "--mode",
        choices=["fixed", "multi"],
        help="Default: fixed unless a profile is provided",
    )
    search.add_argument(
        "--profile",
        choices=["commercial", "research"],
        help="Choose a Multi ranker. Bare --mode multi keeps the research profile.",
    )
    search.add_argument("--limit", type=int, default=3)
    search.add_argument("--min-gap-ms", type=int, default=4000)
    search.add_argument("--min-score", type=float)
    args = parser.parse_args()
    if args.action == "search" and args.mode == "fixed" and args.profile:
        parser.error("--profile requires multi mode. Omit --mode fixed.")
    try:
        if args.action == "models":
            models.install(args.models)
            print(f"Verified {len(models.FILES)} files in {args.models}")
            return
        from .encoder import Gemma
        from .search import VideoIndex

        model = Gemma(args.models)
        if args.action == "index":
            if (
                args.output.suffix != ".npz"
                or args.video.resolve() == args.output.resolve()
            ):
                parser.error("Choose a separate .npz index path")
            if args.output.exists():
                parser.error("Index already exists. Choose a new versioned output path")
            result = model.index(
                args.video,
                asset_id=args.asset_id,
                asset_version=args.asset_version,
                duration_ms=args.duration_ms,
            )
            result.save(args.output)
            print(
                json.dumps(
                    {"index": str(args.output), "duration_ms": result.duration_ms}
                )
            )
        else:
            result = model.search(
                VideoIndex.load(args.index),
                args.query,
                mode=args.mode,
                profile=args.profile,
                limit=args.limit,
                min_gap_ms=args.min_gap_ms,
                min_score=args.min_score,
            )
            print(json.dumps(result, allow_nan=False, separators=(",", ":")))
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{args.action} failed: {exc}\n")


if __name__ == "__main__":
    main()
