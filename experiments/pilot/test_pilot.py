"""Tests need no network access, checkpoints or benchmark labels."""

import unittest
from types import SimpleNamespace

try:
    import numpy as np

    from experiments.pilot import methods, metrics
    from experiments.pilot.methods import Hit
    from experiments.pilot.run import GRIDS
except ModuleNotFoundError as e:
    if e.name not in ("numpy", "scipy"):
        raise
    raise unittest.SkipTest("Install experiments/pilot/requirements.txt") from e


class RetrievalTests(unittest.TestCase):
    def test_equal_windows_and_tail(self):
        hits = methods.windows(np.ones((12, 1)), np.ones(1), stride=5)
        self.assertEqual([(h.start, h.end) for h in hits], [(0, 5), (5, 10), (7, 12)])

    def test_rank_cosine_of_average(self):
        x = np.eye(8)
        q = x[4:8].sum(0) / 2
        hits = methods.windows(x, q, width=4)
        self.assertEqual(hits[0].start, 4)
        self.assertAlmostEqual(hits[0].score, 1.0)

    def test_adaptive_limits_and_flat(self):
        s = np.r_[np.ones(63), np.zeros(10), np.ones(77)]
        a, b = methods.limits(s, Hit(65, 70, 1.0), "adaptive")
        self.assertEqual((a, b), (35, 100))
        self.assertEqual(methods.limits(s * 0, Hit(0, 5, 0.0), "adaptive"), (0, 13))

    def test_single_frame_diagnostic_uses_full_context(self):
        s = np.zeros(150)
        h = Hit(70, 71, 0.0)
        for k in (5, 21, 65):
            a, b = methods.limits(s, h, k)
            self.assertEqual((b - a, (a + b) / 2), (k, 70.5))
        self.assertEqual(methods.limits(s, h, "adaptive"), (60, 81))

    def test_prefix_score(self):
        s = np.array([0.2, 0.1, 0.8, 0.7, 0.6, 0.1])
        a, b = methods.anchored(len(s), 3)
        values = methods.contrast(s, a, b, 2, 0.75, 3)
        for i, j, v in zip(a, b, values, strict=True):
            self.assertTrue(i <= 3 < j)
            left = s[max(0, i - 2) : i]
            both = np.r_[left, s[j : j + 2]]
            center = np.median(s)
            outer = both.mean() - center if len(both) else 0.0
            want = center + (s[i:j].mean() - center - 0.75 * outer) * np.sqrt(
                (j - i) / (j - i + 3)
            )
            self.assertAlmostEqual(v, want)

    def test_dedup_and_order(self):
        h = [Hit(1, 6, 0.1), Hit(0, 5, 0.9), Hit(6, 11, 0.7)]
        self.assertEqual(methods.nms(h), h[1:])

    def test_all_arms_and_flat_rejection(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(112, 8))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        s = x @ x[8]
        hits = methods.windows(x, x[8])
        params = {k: g[0] for k, g in GRIDS.items()}
        for arm in methods.ARMS:
            p, n = methods.refine(x, s, hits, arm, params)
            self.assertGreater(len(p), 0)
            self.assertLessEqual(n, len(x))
            self.assertTrue(
                all(0 <= h.start < h.end <= len(x) and h.end - h.start <= 65 for h in p)
            )
            self.assertEqual(methods.refine(x, 0 * s, hits, arm, params)[0], [])

    def test_split_merge_and_half_open(self):
        gold = [[0, 4], [4, 8]]
        p = [Hit(0, 4, 0.8), Hit(0, 8, 0.7)]
        counts, e, ap = metrics.event_stats(p, gold)
        self.assertEqual(counts["matches"], 2)
        self.assertEqual(counts["split_refs"], 1)
        self.assertEqual(counts["merge_predictions"], 1)
        self.assertEqual(e[1], (4000, 0))
        self.assertEqual(ap, 1.0)
        self.assertEqual(metrics.headline(p[:1], [[4, 8]]).sum(), 0)

    def test_misses_and_empty_queries(self):
        counts, err, ap = metrics.event_stats([], [[0, 2], [5, 8]])
        self.assertEqual(counts["misses"], 2)
        self.assertEqual(counts["empty_queries"], 1)
        self.assertEqual((err, ap), ({}, 0))
        self.assertEqual(metrics.headline([], [[0, 1]]).sum(), 0)
        c, _, _ = metrics.event_stats([Hit(0, 4, 1.0), Hit(1, 5, 0.8)], [[0, 4]])
        self.assertEqual(c["matches"], 1)

    def test_source_blocks(self):
        data = [SimpleNamespace(source=k) for k in ("a", "a", "b")]
        x = np.zeros((3, 5))
        y = np.array([[1.0] * 5, [-1.0] * 5, [0.0] * 5])
        for m in metrics.paired(data, x, y, 100).values():
            self.assertEqual(m["ci95_pp"], [0.0, 0.0])
