"""Data-free invariants for the two-candidate experiment."""

import unittest

try:
    import numpy as np

    from experiments.selector import evidence, inference, models, policy, report
except ModuleNotFoundError as exc:
    if exc.name not in ("numpy", "scipy", "sklearn"):
        raise
    raise unittest.SkipTest("Install the bounds dependencies") from exc


def sample():
    pairs = np.array([[[1.0, 7.0], [3.0, 8.0]], [[1.0, 5.0], [15.0, 20.0]]])
    return evidence.Evidence(
        pairs,
        np.zeros((2, 11)),
        np.array([10.0, 23.0]),
        np.random.default_rng(3).normal(size=(2, 2, 16, 28)).astype(np.float32),
        np.zeros((2, 24)),
        np.array([14, 24]),
        np.array(["p", "q"]),
    )


class TestSelector(unittest.TestCase):
    def test_position_groups_are_exclusive_including_exact_edges(self):
        from experiments.selector.location import partition

        y = np.array([[1.0, 9.0], [0.0, 10.0], [1.0, 10.1], [0.5, 3.0]])
        groups = partition(y, np.full(4, 10.0))
        np.testing.assert_equal(groups["interior"], [True, False, False, False])
        np.testing.assert_equal(groups["near"], [False, True, False, True])
        np.testing.assert_equal(groups["outside"], [False, False, True, False])

    def test_clipped_slots_and_validity(self):
        idx, valid = evidence.indices(np.array([[0.0, 4.0], [4.0, 8.0]]), 16)
        self.assertEqual(idx.shape, (2, 16))
        self.assertTrue((np.diff(idx, axis=1) >= 0).all())
        np.testing.assert_equal(idx[0, 4:12], np.arange(8))
        np.testing.assert_equal(idx[1, 4:12], np.arange(8, 16))
        self.assertFalse(valid[0, :4].any())
        self.assertFalse(valid[1, -4:].any())
        self.assertTrue(((0 <= idx) & (idx < 16)).all())

    def test_pool_ignores_order_but_ordered_features_change(self):
        a, b = sample(), sample()
        b.tape = b.tape[:, :, ::-1].copy()
        np.testing.assert_allclose(
            models.tabular(a, "Pool"), models.tabular(b, "Pool"), atol=1e-6
        )
        self.assertFalse(
            np.array_equal(
                models.tabular(a, "OrderedTree"), models.tabular(b, "OrderedTree")
            )
        )

    def test_shuffle_preserves_the_observations_and_recomputes_differences(self):
        e = sample()
        seq = models.sequence(e, True, 9)
        np.testing.assert_equal(
            np.sort(seq[:, :, :, :28], axis=2), np.sort(e.tape, axis=2)
        )
        np.testing.assert_equal(seq[:, :, 1:, 28:31], np.diff(seq[:, :, :, :3], axis=2))
        np.testing.assert_equal(seq[:, :, 0, 28:32], 0)

    def test_query_wins_ties_and_large_displacements(self):
        pairs = sample().pairs
        out, mask = policy.choose(pairs, np.array([0.0, 1.0]), 0, 8)
        np.testing.assert_equal(mask, [False, False])
        np.testing.assert_equal(out, pairs[:, 0])
        out, mask = policy.choose(pairs, np.ones(2), 0, 8)
        np.testing.assert_equal(mask, [True, False])
        np.testing.assert_equal(out, [pairs[0, 1], pairs[1, 0]])

    def test_switch_limit_is_inclusive(self):
        pairs = np.array([[[0.0, 4.0], [8.0, 12.0]], [[0.0, 4.0], [8.1, 12.1]]])
        np.testing.assert_equal(policy.allowed(pairs, 8), [True, False])
        np.testing.assert_equal(policy.allowed(pairs, None), [True, True])

    def test_switch_both_boundaries_then_repair_only_the_switched_row(self):
        e = sample()
        pred, switch = policy.choose(e.pairs, np.array([1.0, -1.0]), 0)
        raw = {
            "offsets": np.array([[[0.0, 0.0], [-9.0, 9.0]], [[1.0, 2.0], [0.0, 0.0]]]),
            "widths": np.full((2, 2), 50.0),
        }
        r = policy.adjustments(pred, switch, raw, e.duration)
        np.testing.assert_equal(r["BackupEdges"], [[1.5, 9.5], [1.0, 5.0]])
        np.testing.assert_allclose(r["Width"].mean(1), pred.mean(1))
        inference.validate(r, e.duration)

    def test_crossed_edges_retain_original(self):
        pred = np.array([[1.0, 2.0]])
        raw = {
            "widths": np.ones((1, 2)),
            "offsets": np.array([[[9.0, -9.0], [0.0, 0.0]]]),
        }
        r = policy.adjustments(pred, np.array([False]), raw, np.array([4.0]))
        np.testing.assert_equal(r["Edges"], pred)

    def test_half_open_midpoint(self):
        p = np.array([[[1.0, 3.0], [4.0, 6.0]]])
        t = models.targets(p, np.array([[2.0, 5.0]]))
        np.testing.assert_equal(t[0, :2], [1.0, 0.0])
        self.assertLess(t[0, 4], 0)

    def test_opportunity_counts_do_not_assume_a_perfect_choice(self):
        q = np.array([1, 1, 0, 0, 0], bool)
        f = np.array([0, 1, 1, 0, 1], bool)
        s = np.array([1, 1, 1, 1, 0], bool)
        d = report.routing(q, f, s, s)
        self.assertEqual(d["won"], 1)
        self.assertEqual(d["lost"], 1)
        self.assertEqual(d["either_pct"], 80.0)
        self.assertEqual(d["opportunities_within_limit"], 1)
        self.assertEqual(d["correct_when_decisive"], 1)
        self.assertEqual(d["decisive"], 3)

    def test_invalid_switch_rejected(self):
        with self.assertRaises(ValueError):
            report.routing(*[np.array([True])] * 3, np.array([False]))

    def test_no_information_from_test_normalization(self):
        norm = models.standardize(np.array([[2.0], [4.0]]))
        np.testing.assert_equal(norm(np.array([[4.0], [800.0]])), [[1.0], [5.0]])

    def test_end_to_end_one_at_a_time(self):
        bank = models.Rankers.__new__(models.Rankers)

        class Fixed:
            def __init__(self, number):
                self.number = number

            def predict(self, x):
                return np.full(len(x), self.number)

        bank.trees = {k: Fixed(0.3) for k in ("Geometry", "Pool", "OrderedTree")}
        bank.ordered = bank.shuffled = lambda e: np.full(len(e.pairs), 0.4)
        bank.cuts = [[Fixed(-0.9), Fixed(0.1), Fixed(7)] for _ in range(2)]
        e = sample()
        raw = bank.predict(e)
        for mode in policy.REPAIRS:
            plan = {"selected": "Fusion", "cap_s": 8, "threshold": 0.0, "repair": mode}
            estimate, _ = policy.apply(e, raw, plan)
            for i in range(2):
                one = evidence.Evidence(**{k: v[i : i + 1] for k, v in vars(e).items()})
                np.testing.assert_allclose(
                    bank.select_one(one, plan), estimate["Final"][i]
                )
