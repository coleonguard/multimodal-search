"""Deterministic tests on synthetic sequences, with no dataset downloads."""

import unittest
from itertools import product
from types import SimpleNamespace

try:
    import numpy as np

    from experiments.bounds import action, evaluate, language, multi, regression, repair
    from experiments.pilot.methods import Hit
except ModuleNotFoundError as e:
    if e.name not in ("numpy", "scipy", "sklearn"):
        raise
    raise unittest.SkipTest("Install experiments/bounds/requirements.txt") from e


class Checks(unittest.TestCase):
    def test_holdout_sources_and_repeated_phrases(self):
        rows = [(str(i), str(i), "take spoon.", 0.0, 1.0) for i in range(10)]
        vids = {str(i): np.eye(10)[i : i + 1] for i in range(10)}
        assigned, removed = language.split(rows, vids, {v: v for v in vids})
        self.assertEqual(removed, 0)
        self.assertEqual((assigned == 0).sum(), 2)
        self.assertEqual((assigned == -1).sum(), 8)
        # Near-identical copies are removed from the lower priority group.
        vids = {v: np.ones((1, 10)) for v in vids}
        _, removed = language.split(rows, vids, {v: v for v in vids})
        self.assertEqual(removed, 8)

    def test_wrong_moment_is_charged(self):
        y = np.array([[1.0, 3.0], [1.0, 3.0]])
        p = np.array([[1.0, 3.0], [8.0, 10.0]])
        d = regression.metric(regression.scores(y, p))
        self.assertEqual((d["center"], d["mean_ms"], d["p95_ms"]), (50, 3500, 7000))
        self.assertEqual(d["both500"], 50)

    def test_point_hit_and_bounds_are_distinct(self):
        y = np.array([[4.0, 6.0]])
        d = regression.metric(regression.scores(y, np.array([[0.0, 10.0]])))
        self.assertEqual((d["center"], d["iou50"], d["both1000"]), (100, 0, 0))
        d = regression.metric(regression.scores(y, np.array([[4.0, 8.0]])))
        self.assertEqual(d["center"], 0)

    def test_interval_limits(self):
        p = regression.project(
            np.array([[-1.0, 2.0], [8.0, 7.0], [10.0, 11.0]]), np.array([5.0, 8.0, 9.0])
        )
        np.testing.assert_allclose(p, [[0, 2], [7.5, 8], [8.5, 9]])

    def test_viterbi_agrees_with_exhaustive_search(self):
        rng = np.random.default_rng(5)
        s = rng.normal(size=(6, 3))
        cost = rng.random(5)

        def utility(p):
            return s[np.arange(len(s)), p].sum() - cost[np.diff(p) != 0].sum()

        want = max(utility(p) for p in product(range(3), repeat=6))
        self.assertAlmostEqual(utility(action.decode(s, cost)), want)

    def test_snap_keeps_half_open_segments_contiguous(self):
        y = np.array([0, 1, 0, 1, 2, 2, 2, 2, 0, 1, 2])
        r = action.snap(action.runs(y), np.arange(len(y) - 1), 6)
        self.assertTrue(np.all(r[:, 1] < r[:, 2]))
        self.assertEqual((r[0, 1], r[-1, 2]), (0, len(y)))
        np.testing.assert_equal(r[:-1, 2], r[1:, 1])

    def test_one_ref_two_predictions_and_reverse(self):
        p = np.array([[2, 0, 15], [2, 15, 30]])
        g = np.array([[2, 0, 30]])
        counts, errors = action.match(p, g, 30)
        self.assertEqual(counts.tolist(), [1, 2, 1, 1, 1, 0])
        self.assertEqual(max(errors[0]), 500)
        self.assertEqual(action.match(g, p, 15)[0].tolist(), [2, 1, 1, 0, 0, 1])

    def test_class_mismatch_and_empty_predictions(self):
        g = np.array([[1, 1, 3]])
        p = np.array([[2, 1, 3]])
        self.assertEqual(action.match(p, g, 15)[0].tolist(), [1, 1, 0, 0, 0, 0])
        self.assertEqual(action.match(p[:0], g, 15)[0].tolist(), [1, 0, 0, 0, 0, 0])

    def test_participant_bootstrap_keeps_siblings(self):
        for ids in evaluate.bootstrap(np.array([1, 1, 2]), rep=20):
            self.assertEqual(sum(ids == 0), sum(ids == 1))

    def test_suppress_nested_predictions_preserves_disjoint_repeats(self):
        hits = [Hit(0, 10, 0.9), Hit(1, 2, 0.8), Hit(10, 16, 0.7)]
        self.assertEqual(multi.suppress(hits, 0.25), [hits[0], hits[2]])

    def test_valley_requires_a_sustained_gap_between_strong_peaks(self):
        d = SimpleNamespace(base=[Hit(0, 10, 1.0)], soft=np.ones(10))
        d.soft[4] = -1
        self.assertEqual(multi.valleys(d, 0.1, -0.4, 2), d.base)
        d.soft[5] = -1
        hits = multi.valleys(d, 0.1, -0.4, 2)
        self.assertEqual([(h.start, h.end) for h in hits], [(0, 4), (6, 10)])
        d.soft[6:] = 0.1
        self.assertEqual(multi.valleys(d, 0.1, -0.4, 2), d.base)

    def test_gap_repair_needs_an_internal_winning_class(self):
        segment = np.array([[0, 0, 10]])
        s = np.zeros((10, 2))
        s[:, 0] = 1
        s[:2, 1] = 2
        np.testing.assert_equal(repair.reopen(segment, s, 0.1, 0.1, 2), segment)
        s[4:7, 1] = 2
        np.testing.assert_equal(
            repair.reopen(segment, s, 0.1, 0.1, 2), [[0, 0, 4], [1, 4, 7], [0, 7, 10]]
        )

    def test_no_class_signal_cannot_become_an_event(self):
        d = SimpleNamespace(
            z=np.zeros(15), allowed=np.ones(15, bool), seed=np.ones(15, bool)
        )
        self.assertEqual(multi.path(d, 0.25, 1.0, 0), [])
