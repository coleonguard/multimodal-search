"""Offline ranker selection and packaging tests. No media or training files required."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from prod import encoder, ranking
from prod.__main__ import main
from prod.search import VideoIndex


class Profiles(unittest.TestCase):
    def setUp(self):
        frames = np.tile([1, 0], (120, 1))
        frames[12:52] = [0, 1]
        self.index = VideoIndex(
            frames, asset_id="test", asset_version=2, encoder=encoder.ENCODER_ID
        )
        self.q = [0, 1]

    def test_selection_and_compatibility(self):
        fixed = self.index.search(self.q)
        self.assertEqual(fixed, self.index.search(self.q, mode="fixed"))
        self.assertNotIn("profile", fixed)
        research = self.index.search(self.q, mode="multi")
        self.assertEqual(research, self.index.search(self.q, profile="research"))
        self.assertEqual(research["ranker_id"], "multi-charades-v1")
        new = self.index.search(self.q, profile="commercial")
        self.assertEqual(
            new, self.index.search(self.q, mode="multi", profile="commercial")
        )
        self.assertEqual(new["mode"], "multi")
        self.assertEqual(new["profile"], "commercial")
        self.assertEqual(new["ranker_id"], "multi-breakfast-fineart-v1")
        self.assertEqual(
            [x["matches"][0]["end_ms"] for x in (research, new)], [11000, 14000]
        )
        first = next(self.index.ranked(self.q, profile="commercial"))
        self.assertEqual((first.start_ms, first.end_ms), (2000, 14000))
        self.assertEqual(first.score, new["matches"][0]["score"])
        self.assertFalse(
            self.index.search(self.q, profile="commercial", min_score=first.score + 1)[
                "matches"
            ]
        )

    def test_invalid_combinations(self):
        for options in (
            {"profile": "../research"},
            {"profile": ""},
            {"mode": "fixed", "profile": "commercial"},
        ):
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    self.index.search(self.q, **options)
                with self.assertRaises(ValueError):
                    self.index.ranked(self.q, **options)

    def test_independent_deployments_and_no_fallback(self):
        self.addCleanup(ranking.load.cache_clear)
        for profile, other in (("commercial", "research"), ("research", "commercial")):
            raw = (ranking.ROOT / profile / "multi.json").read_bytes()
            swapped = (ranking.ROOT / other / "multi.json").read_bytes()
            with (
                tempfile.TemporaryDirectory() as tmp,
                patch.object(ranking, "ROOT", Path(tmp)),
            ):
                path = Path(tmp) / profile / "multi.json"
                path.parent.mkdir()
                path.write_bytes(raw)
                ranking.load.cache_clear()
                self.assertEqual(
                    self.index.search(self.q, profile=profile)["profile"], profile
                )
                with self.assertRaises(FileNotFoundError):
                    self.index.search(self.q, profile=other)
                for payload in (swapped, raw + b" "):
                    path.write_bytes(payload)
                    ranking.load.cache_clear()
                    with self.assertRaisesRegex(ValueError, "checksum"):
                        self.index.search(self.q, profile=profile)
                self.assertEqual(self.index.search(self.q)["mode"], "fixed")

    def test_fit_matches_checked_in_artifact(self):
        fit = json.loads(
            Path(__file__).with_name("commercial").joinpath("fit.json").read_text()
        )
        self.assertEqual(fit["sha256"], ranking.DIGESTS["commercial"])
        self.assertEqual(
            ranking.load("commercial"), ranking.Ranker(**fit["selected"]["ranker"])
        )
        self.assertEqual(
            fit["selected"], max(fit["trials"], key=lambda row: row["validation_iou"])
        )

    def test_context_and_tail(self):
        for n in [1, 6, 25, 96, 173]:
            x = np.random.default_rng(n).normal(size=n)
            a, b, mean, flank, seconds = ranking.features(x, 4)
            z = (x - x.mean()) / max(x.std(), 1e-7)
            for i, (l, r) in enumerate(zip(a, b, strict=True)):
                outside = np.r_[z[max(l - 12, 0) : l], z[r : r + 12]]
                self.assertAlmostEqual(mean[i], z[l:r].mean())
                self.assertAlmostEqual(flank[i], outside.mean() if len(outside) else 0)
                self.assertEqual(seconds[i], (r - l) / 4)
            self.assertEqual(b.max(), n)
        small = VideoIndex([[1, 0]], asset_id="short", asset_version=0, duration_ms=50)
        self.assertEqual(
            small.search(self.q, profile="commercial")["matches"][0]["end_ms"], 50
        )

    def test_cli_and_gemma_forward_to_saved_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "index.npz"
            self.index.save(path)
            for profile in ["commercial", "research"]:
                args = ["prod", "search", str(path), "query", "--profile", profile]
                out = io.StringIO()
                with (
                    patch.object(sys, "argv", args),
                    patch.object(encoder.Gemma, "text", return_value=self.q),
                    redirect_stdout(out),
                ):
                    main()
                self.assertEqual(
                    json.loads(out.getvalue()),
                    self.index.search(self.q, profile=profile),
                )
