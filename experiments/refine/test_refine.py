"""Small data-free regression checks for edge scoring, reading and grouping."""

import json
import unittest
from types import SimpleNamespace

try:
    import numpy as np

    from experiments.pilot.methods import Hit
    from experiments.refine import edges, features, groups, local, policy, score
except ModuleNotFoundError as e:
    if e.name not in ("numpy", "scipy", "sklearn"):
        raise
    raise unittest.SkipTest("Install the bounds experiment dependencies") from e


def scene(n=1, width=12):
    x = np.zeros((n, 70))
    x[:, 0] = width * 0.5
    x[:, 14] = 1.0
    q = np.tile([[1.0, 0.0]], (n, 1))
    sim = np.tile(np.arange(width, dtype=float), (n, 1))
    extra = [
        np.column_stack((np.arange(width) + 0.5, np.zeros(width))) for _ in range(n)
    ]
    return features.Batch(
        x, np.zeros((n, 6)), q, sim, np.zeros_like(sim), np.arange(n), extra
    )


class Checks(unittest.TestCase):
    def test_reversed_features_point_into_action(self):
        b = scene()
        i = np.array([0, 0])
        side = np.array([0, 1])
        matrix, reads = edges.matrix(b, np.zeros((1, 11)), i, side, np.array([8, 8]))
        np.testing.assert_equal(matrix[:, 21:23], [[3, 4], [4, 3]])
        self.assertEqual(reads.sum(), 0)
        m, reads = edges.matrix(b, np.zeros((1, 11)), i, side, np.array([9, 9]))
        np.testing.assert_equal(m[:, 21:23], [[4.5, 5.5], [5.5, 4.5]])
        self.assertEqual(reads.sum(), 8)

    def test_variable_durations(self):
        b = scene(2)
        b.x[1, 0] = 3.0
        i, side, t = edges.grid(b)
        self.assertEqual(len(t), 36)
        self.assertTrue(np.all(t[side == 1] >= 2))
        self.assertTrue(np.all(t[side == 0] < 4 * b.duration[i[side == 0]]))
        m, _ = edges.matrix(b, np.zeros((2, 11)), i, side, t)
        self.assertEqual(m.shape, (36, 30))
        self.assertTrue(np.isfinite(m).all())

    def test_probabilistic_edges_known_transition(self):
        t = np.arange(13) * 0.5
        f = np.array([[t >= 2, t <= 4]], float)
        d = np.array([6.0])
        p = np.array([[2.0, 4.0]])
        np.testing.assert_equal(policy.expected(f, d), p)
        np.testing.assert_equal(
            policy.choose(policy.risks(f), np.zeros_like(f), d, p, 0, 0, 20), p
        )
        tail = policy.tail_risk(f, d, 1)
        self.assertEqual(tail[0, 0, 4], 0)
        self.assertEqual(tail[0, 0, 10], 1)
        self.assertEqual(tail[0, 1, 1], 1)

    def test_one_edge_can_change(self):
        p = {k: np.array([[1.0, 5.0]]) for k in policy.BASE}
        p["5s"] = np.array([[2.0, 4.0]])
        near = np.zeros((1, 2, 13))
        near[0, 0, 4] = 0.8
        near[0, 1, 8] = 0.1
        np.testing.assert_equal(policy.gate(p, near, 0.2), [[2.0, 5.0]])
        np.testing.assert_equal(
            policy.fallback(np.array([[6.0, 4.0]]), p["5s"]), p["5s"]
        )

    def test_only_uncertain_edge_gets_more_frames(self):
        b = scene()
        near = np.zeros((1, 2, 13))
        near[0, 0, 4] = 0.9
        model = SimpleNamespace(
            predict_proba=lambda x: np.tile([[0.1, 0.9]], (len(x), 1))
        )
        start = np.array([[2.0, 4.0]])
        out, reads, weak, _ = local.refine(
            model, b, np.zeros((1, 11)), near, start, 0.15
        )
        np.testing.assert_equal(weak, [[False, True]])
        self.assertGreater(reads[0], 0)
        self.assertEqual(out["Recheck4"][0, 0], 2.0)
        self.assertNotEqual(out["Recheck4"][0, 1], 4.0)
        np.testing.assert_equal(out["Recheck2"], start)

    def test_skip_all_reads_if_confident(self):
        b = scene()
        b.extra = None
        start = np.array([[2.0, 4.0]])
        out, reads, weak, _ = local.refine(
            None, b, None, np.ones((1, 2, 13)), start, 0.5
        )
        self.assertEqual(reads.sum(), 0)
        self.assertFalse(weak.any())
        np.testing.assert_equal(out["Recheck4"], start)

    def test_reversible_grouping_with_interleaved_ranks(self):
        h = [
            Hit(1, 10, 0.8),
            Hit(2, 5, 0.7),
            Hit(11, 15, 0.7),
            Hit(3, 6, 0.6),
            Hit(13, 17, 0.4),
        ]
        for k in range(1, 6):
            packed = groups.group(h, k)
            self.assertEqual(groups.expand(packed), h)
            self.assertEqual(groups.visible(packed)[:k], h[:k])
        packed = groups.group(h, 1)
        self.assertEqual(groups.visible(packed), [h[0], h[2]])
        self.assertEqual(json.loads(groups.payload(packed))[0]["alternates"], 2)

    def test_grouping_does_not_hide_nonoverlapping_repeats(self):
        self.assertEqual(groups.group([]), [])
        h = [Hit(0, 2, 0.5), Hit(2, 3, 0.5)]
        self.assertEqual(groups.visible(groups.group(h)), h)

    def test_paired_accounting(self):
        a = np.array([True, True, True, False, False])
        b = np.array([True, True, False, True, False])
        self.assertEqual(
            score.changes(a, b), {"retained": 2, "lost": 1, "gained": 1, "neither": 1}
        )

    def test_errors_partition_on_the_same_first_prediction(self):
        v = np.zeros((2, 7))
        v[0, 0] = 1
        v[:, 3:5] = [[10, 20], [30, 40]]
        split = score.error_breakdown(v)
        self.assertEqual(split["hits"]["mean_ms"], 15)
        self.assertEqual(split["misses"]["mean_ms"], 35)
        self.assertEqual(split["miss_share_abs_error_pct"], 70)
        self.assertEqual(split["tail_edges_from_misses"], 1)
        self.assertIsNone(score.error_breakdown(np.zeros((1, 7)))["hits"])

    def test_alternatives_do_not_mix_two_partial_intervals(self):
        gold = np.tile([[4.0, 8.0]], (2, 1))
        from experiments.bounds.regression import scores

        first = scores(gold, np.array([[4.0, 15.0], [12.0, 16.0]]))
        backup = scores(gold, np.array([[0.0, 8.0], [4.0, 8.0]]))
        rates = score.alternatives(first, backup, np.array([True, False]))
        self.assertEqual(rates["both1000"]["recovered"], 0)
        self.assertEqual(rates["moment"]["recovered"], 1)
        self.assertEqual(rates["extra_candidates"], 1)
