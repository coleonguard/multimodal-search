"""Offline regression tests for the exported worker. No weights or media needed."""

import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.retrieve import assets, gemma, rank
from prod import encoder, models
from prod.intervals import preview_ranks
from prod.search import VideoIndex


def build(frames, **kwargs):
    return VideoIndex(frames, asset_id="clip_17", asset_version=3, **kwargs)


def spans(response):
    return [[h["start_ms"] / 1000, h["end_ms"] / 1000] for h in response["matches"]]


class Ranking(unittest.TestCase):
    def test_against_experiment(self):
        settings = json.loads(Path(rank.__file__).with_name("lock.json").read_text())[
            "visual"
        ]
        rng = np.random.default_rng(593)
        for n, fps in [
            (1, 4),
            (18, 4),
            (20, 4),
            (21, 4),
            (73, 4),
            (93, 2),
            (61, 1),
            (2203, 4),
        ]:
            with self.subTest(frames=n, fps=fps):
                x = rng.normal(size=(n, 32)).astype("f")
                x /= np.linalg.norm(x, axis=1, keepdims=True)
                q = rng.normal(size=32).astype("f")
                q /= np.linalg.norm(q)
                index = build(x, step_ms=1000 // fps)
                for gap in (0, rank.GAP):
                    ref = rank.fixed_windows(x, q, fps=fps, gap=gap)
                    got = index.search(q, min_gap_ms=int(gap * 1000))
                    np.testing.assert_array_equal(
                        spans(got), ref[np.isfinite(ref[:, 0])]
                    )
                parts = rank.terms(x @ q, 1 / fps, n / fps, np.zeros(33))
                ref = rank.rank(parts, settings)
                multi = index.search(q, mode="multi")
                np.testing.assert_array_equal(spans(multi), ref[np.isfinite(ref[:, 0])])
                for result in (got, multi):
                    self.assertEqual(
                        json.loads(json.dumps(result, allow_nan=False)), result
                    )
                    raw = list(index.ranked(q, mode=result["mode"]))
                    self.assertEqual(
                        [r["rank"] for r in result["matches"]], preview_ranks(raw)
                    )
                    for m in result["matches"]:
                        self.assertLessEqual(m["start_ms"], m["evidence"]["peak_ms"])
                        self.assertLess(m["evidence"]["peak_ms"], m["end_ms"])
                        for a, b in m["verify_ms"]:
                            self.assertTrue(0 <= a < b <= index.duration_ms)

    def test_stable_ties_and_threshold(self):
        index = build(np.tile([1, 0], (73, 1)))
        rows = list(index.ranked([3, 0]))
        self.assertEqual(
            [r.start_ms for r in rows], list(range(0, 14000, 1000)) + [13250]
        )
        self.assertEqual(rows[-1].end_ms, 18250)
        self.assertEqual(
            [m["rank"] for m in index.search([1, 0])["matches"]], [1, 5, 9]
        )
        self.assertEqual(index.search([-1, 0], min_score=0)["matches"], [])
        self.assertEqual(len(index.search([1, 0], min_score=1, limit=1)["matches"]), 1)
        self.assertEqual(next(index.ranked([1, 0], mode="multi")).end_ms, 8000)

    def test_partial_tail_and_short_sources(self):
        v = build([[1, 0], [0, 3]], duration_ms=310)
        (hit,) = v.search([0, 1])["matches"]
        self.assertEqual((hit["start_ms"], hit["end_ms"]), (0, 310))
        self.assertEqual(hit["evidence"]["peak_ms"], 250)
        self.assertEqual(hit["verify_ms"], [[0, 250], [60, 310]])
        self.assertAlmostEqual(hit["score"], 2**-0.5, places=6)
        self.assertEqual(
            build([[1, 0], [-1, 0]]).search([1, 0])["matches"][0]["score"], 0
        )

    def test_bad_inputs(self):
        for x in ([], [[]], [3], [[0, 0]], [[1, np.nan]], [[np.inf, 1]], [[1j, 2]]):
            with self.subTest(x=x), self.assertRaises(ValueError):
                build(x)
        for kw in (
            {"duration_ms": 0},
            {"duration_ms": 251},
            {"step_ms": 33},
            {"step_ms": False},
            {"encoder": ""},
        ):
            with self.assertRaises(ValueError):
                build([[1, 0]], **kw)
        index = build([[1, 0]])
        for query in ([1], [[1, 0]], [0, 0], [np.inf, 0]):
            with self.assertRaises(ValueError):
                index.search(query)
        for kw in (
            {"mode": "other"},
            {"limit": 0},
            {"min_score": float("nan")},
            {"min_gap_ms": -1},
        ):
            with self.assertRaises(ValueError):
                index.search([1, 0], **kw)

    def test_cache_is_independent_of_caller_and_pickle_free(self):
        x = np.eye(3)
        index = build(x)
        x[:] = 0
        before = index.search([1, 0, 0])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "index.npz"
            index.save(p)
            with np.load(p, allow_pickle=False) as contents:
                self.assertEqual(set(contents), {"schema", "metadata", "frames"})
                np.testing.assert_array_equal(contents["frames"], np.eye(3))
            loaded = VideoIndex.load(p)
            self.assertEqual(loaded.search([1, 0, 0]), before)
            self.assertEqual((loaded.asset_id, loaded.asset_version), ("clip_17", 3))
            np.savez(p, frames=np.eye(3))
            with self.assertRaises(ValueError):
                VideoIndex.load(p)
            np.savez(p, schema=100, metadata="{}", frames=np.eye(3))
            with self.assertRaises(ValueError):
                VideoIndex.load(p)
            np.savez(p, schema=1, metadata="{}", frames=np.array([object()]))
            with self.assertRaises(ValueError):
                VideoIndex.load(p)


class Encoding(unittest.TestCase):
    def test_model_revision_matches_benchmark(self):
        for name, (size, digest) in models.FILES.items():
            url, size_ref, sha = assets.FILES[name]
            self.assertTrue(url.startswith(models.BASE))
            self.assertEqual((size, digest), (size_ref, sha))

    def test_download_verification(self):
        class Chunk(io.BytesIO):
            status = 206

            @property
            def headers(self):
                return {"Content-Range": "bytes 0-4/5"}

        pinned = {"tokenizer.json": (5, hashlib.sha256(b"right").hexdigest())}
        with (
            tempfile.TemporaryDirectory() as tmp,
            redirect_stdout(io.StringIO()),
            patch.object(models, "FILES", pinned),
            patch.object(
                models, "urlopen", side_effect=[Chunk(b"wrong"), Chunk(b"right")]
            ) as get,
        ):
            p = Path(tmp) / "tokenizer.json"
            with self.assertRaises(ValueError):
                models.install(tmp)
            self.assertFalse(p.exists())
            models.install(tmp)
            models.install(tmp)
            self.assertEqual(get.call_count, 2)
            self.assertEqual(p.read_bytes(), b"right")
            p.write_bytes(b"bogus")
            with self.assertRaises(ValueError):
                models.checked(tmp, p.name)

    def test_model_inputs_match_reference(self):
        class Stub:
            def run(self, names, inputs):
                self.inputs = inputs
                n = len(next(iter(inputs.values())))
                if "pixel_values" in inputs:
                    return [np.ones((n, 66, 512), np.float32)]
                return [np.ones((n, 768), np.float32)]

        adapter = encoder.Gemma()
        adapter._vision = Stub()
        adapter._model = Stub()
        reference = Stub()
        pixels = np.random.default_rng(103).integers(
            0, 256, (2, 288, 528, 3), dtype=np.uint8
        )
        f = gemma.patches(reference, pixels)
        adapter._patches(pixels)
        for k, v in reference.inputs.items():
            np.testing.assert_array_equal(adapter._vision.inputs[k], v)
        gemma.visual(reference, f[:, None], False)
        with patch.object(encoder, "_decode", return_value=(x for x in [pixels])):
            index = adapter.index(
                "local.mp4", asset_id="a", asset_version=0, duration_ms=500
            )
        self.assertEqual(index.duration_ms, 500)
        self.assertEqual(index.encoder, encoder.ENCODER_ID)
        for k, v in reference.inputs.items():
            np.testing.assert_array_equal(adapter._model.inputs[k], v)
        with self.assertRaises(ValueError):
            adapter.search(build([[1, 0]]), "mismatched encoder")
        with self.assertRaises(ValueError):
            adapter.text("  ")

    def test_end_uses_video_duration_if_consistent(self):
        with patch.object(subprocess, "check_output") as probe:
            for stream, container, expected in [
                ("1.11", "1.2", 1110),
                (None, "1.21", 1210),
                ("1.26", "1.27", 1250),
                (None, None, 1250),
            ]:
                probe.return_value = json.dumps(
                    {
                        "streams": [{"duration": stream}],
                        "format": {"duration": container},
                    }
                )
                self.assertEqual(encoder._duration_ms(__file__, 5), expected)

    def test_cli_refuses_to_replace_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "index.npz"
            path.write_bytes(b"keep")
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "prod",
                    "index",
                    "a.mp4",
                    str(path),
                    "--asset-id",
                    "v",
                    "--asset-version",
                    "3",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("already exists", result.stderr)
            self.assertEqual(path.read_bytes(), b"keep")
