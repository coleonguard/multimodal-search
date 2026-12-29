"""Invariants for the reconstruction, query alignment, ranking and evaluation."""

import unittest

import numpy as np

from experiments.pilot import methods
from experiments.retrieve import bridge, gemma, learned, measure, panel, predict, rank


class TestReconstruction(unittest.TestCase):
    def test_four_frames_per_second_with_full_tail(self):
        rng = np.random.default_rng(9)
        x = bridge.unit(rng.normal(size=(73, 14)))
        q = bridge.unit(rng.normal(size=14))
        for step in (0.25, 1, 5):
            p = rank.fixed_windows(x, q, stride_s=step)
            hits = methods.windows(x, q, stride=int(step * 4), width=20)
            np.testing.assert_array_equal(
                p, [[h.start / 4, h.end / 4] for h in hits[:3]]
            )
            self.assertEqual(rank.grid(18.25, 5, step)[-1].tolist(), [13.25, 18.25])

    def test_short_and_invalid_clips(self):
        p = rank.fixed_windows(np.ones((10, 3)), np.ones(3))
        np.testing.assert_array_equal(p[0], [0, 2.5])
        self.assertTrue(np.isnan(p[1:]).all())
        with self.assertRaises(ValueError):
            rank.fixed_windows(np.ones((10, 3)), np.ones(4))
        with self.assertRaises(ValueError):
            rank.fixed_windows(np.ones((25, 3)), np.ones(3), stride_s=0.1)
        with self.assertRaises(ValueError):
            rank.fixed_windows(np.empty((0, 3)), np.ones(3))

    def test_distinct_peaks_keep_first(self):
        x = rank.grid(19, 5)
        z = np.arange(len(x), dtype=float)
        raw = rank.top(x, z)
        many = rank.top(x, z, gap=4)
        np.testing.assert_equal(raw[0], many[0])
        np.testing.assert_equal(raw[:, 0], [14, 13, 12])
        np.testing.assert_equal(many[:, 0], [14, 10, 6])

    def test_joint_tokens_keep_order(self):
        class Stub:
            def run(self, fields, kw):
                return [kw]

        x = np.arange(4 * 66 * 512, dtype=np.float32).reshape(4, 66, 512)
        images = gemma.visual(Stub(), x[:, None], False)
        joint = gemma.visual(Stub(), x[None, 1::2], True)
        self.assertEqual(images["input_ids"].shape, (4, 70))
        self.assertEqual(joint["input_ids"].shape, (1, 138))
        self.assertEqual(int((images["input_ids"] == 258880).sum()), 264)
        self.assertEqual(int((joint["input_ids"] == 258884).sum()), 132)
        np.testing.assert_array_equal(joint["video_features"], x[1::2].reshape(-1, 512))
        self.assertEqual(joint["audio_features"].size, 0)

    def test_patches_are_row_major_and_rescaled(self):
        class Stub:
            def run(self, fields, kw):
                self.kw = kw
                return [np.zeros((66, 512), "f")]

        stub = Stub()
        rgb = np.zeros((1, 288, 528, 3), dtype="uint8")
        rgb[0, 0, 16] = [0, 255, 0]
        self.assertEqual(gemma.patches(stub, rgb).shape, (1, 66, 512))
        kw = stub.kw
        np.testing.assert_array_equal(
            kw["pixel_position_ids"][0, [1, 33]], [[1, 0], [0, 1]]
        )
        np.testing.assert_array_equal(kw["pixel_values"][0, 1, :3], [0, 1, 0])


class TestPanel(unittest.TestCase):
    def test_group_limits(self):
        rows = [(str(i), str(i % 2), "q", i) for i in range(75)] * 2
        direct = panel.subset(rows, dict.fromkeys([r[0] for r in rows], 24))
        large = panel.broad(rows, direct)
        self.assertEqual(len(direct), 2)
        self.assertEqual(len(large), 40)
        self.assertLessEqual(set(direct), set(large))
        self.assertEqual(large, panel.broad(rows[::-1], direct))

    def test_exact_and_near_duplicate_checks(self):
        x = {
            "o": ([1, 0, 0], "1"),
            "a": ([0, 1, 0], "1"),
            "b": ([1, 0.01, 0], "2"),
            "c": ([0, 0, 1], "3"),
            "d": ([0, 0.1, 1], "4"),
        }
        kept, info = bridge.accepted(["a", "b", "c", "d"], ["o"], x.__getitem__)
        self.assertEqual(kept, ["c"])
        self.assertEqual(info["excluded"], 3)

    def test_window_statistics_include_only_available_fraction(self):
        x = np.array([0, 1, 3.0])
        prior = np.zeros(33)
        spans, mean, *_ = rank.terms(x, 2, 4.5, prior)
        i = np.flatnonzero((spans == [2.5, 4.5]).all(1))[0]
        z = rank.standard(x)
        self.assertAlmostEqual(mean[i], 0.75 * z[1] + 0.25 * z[2])
        with self.assertRaises(ValueError):
            rank.terms(x[:2], 2, 4.5, prior)
        p, features = learned.design(x, 2, 4.5, prior)
        np.testing.assert_array_equal(spans, p)
        self.assertTrue(np.isfinite(features).all())

    def test_no_cross_candidate_credit_or_duplicate_seconds(self):
        y = np.array([[5, 10.0]])
        p = np.array([[[5, 7], [6, 9.9], [8, 10]]])
        m, _, _ = measure.stats(y, p)
        self.assertEqual(m["mean_union_s"], 5)
        self.assertEqual(m["both1000_top3"], 100.0)
        p[0, 1, 0] = 6.5
        m, _, _ = measure.stats(y, p)
        self.assertEqual(m["both1000_top3"], 0.0)
        self.assertEqual(m["mean_ms"], 1500.0)

    def test_misses_included_and_half_open(self):
        y = np.array([[5, 9], [20, 25]])
        p = np.full((2, 3, 2), np.nan)
        p[:, 0] = [[7, 11], [0, 5]]
        p[0, 1] = [3, 7]
        predict.validate({"valid": p}, np.array([25, 25]))
        m, _, _ = measure.stats(y, p)
        self.assertEqual(m["center"], 0.0)
        self.assertEqual(m["top3"], 50.0)
        self.assertEqual(m["mean_ms"], 11000.0)
        self.assertEqual(m["p95_ms"], 20000.0)
        self.assertEqual(m["mean_returned"], 1.5)
        p[1, 2] = [10, 18]
        with self.assertRaises(ValueError):
            predict.validate({"invalid": p}, np.array([25, 25]))


class TestPreview(unittest.TestCase):
    def test_preserves_first_and_existing_links(self):
        from prod.intervals import Hit, preview_ranks

        hits = [
            Hit(0, 5000, 1.0),
            Hit(1000, 6000, 0.99, 1),
            Hit(4000, 9000, 0.8),
            Hit(7000, 12000, 0.7),
            Hit(8000, 13000, 0.3),
        ]
        self.assertEqual(preview_ranks(hits), [1, 3, 5])
        self.assertEqual(preview_ranks(hits, min_gap_ms=0), [1, 2, 3])
        self.assertEqual(hits[1].related_to, 1)
        self.assertEqual(preview_ranks([]), [])
        with self.assertRaises(ValueError):
            preview_ranks(hits, min_gap_ms=-1)

    def test_preview_matches_experimental_ranking(self):
        from prod.intervals import Hit, preview_ranks

        model = np.random.default_rng(238)
        for duration in [4.5, 5.0, 8.0, 18.25, 28, 180]:
            spans = rank.grid(duration, 5)
            scores = model.uniform(size=len(spans))
            order = np.argsort(-scores, kind="stable")
            hits = [
                Hit(
                    round(1000 * spans[i, 0]),
                    round(1000 * spans[i, 1]),
                    float(scores[i]),
                )
                for i in order
            ]
            chosen = preview_ranks(hits)
            preds = rank.top(spans, scores, rank.GAP)
            np.testing.assert_array_equal(
                spans[order[np.array(chosen) - 1]], preds[: len(chosen)]
            )
            self.assertTrue(np.isnan(preds[len(chosen) :]).all())
