"""Small, offline checks of split membership, prototype construction and fitting."""

import unittest

import numpy as np

from . import data, train


class Training(unittest.TestCase):
    def test_split_protection(self):
        people = [*train.FIT, *train.VALID, *train.TEST]
        self.assertEqual(sorted(people), list(range(3, 55)))
        self.assertTrue(set(data.ART).isdisjoint(p.split("/")[-1] for p in data.SMOKE))
        for participant in [*train.VALID, *train.TEST]:
            with self.assertRaises(ValueError):
                train.prototypes({f"P{participant:02d}_cam01": (np.eye(2), 0.5, [])})

    def test_queries_never_use_own_subject_or_repeated_targets(self):
        single = [("act", 0, 0.25)]
        clips = {
            "P29_a": (np.eye(2), 0.5, single),
            "P29_b": (np.eye(2), 0.5, single),
            "P30_a": (np.eye(2)[::-1], 0.5, single),
        }
        bank = train.prototypes(clips)
        self.assertEqual(set(bank["act"]), {29, 30})
        clips["P31_a"] = (np.eye(2), 0.5, [*single, ("act", 0.25, 0.5)])
        clips["P32_a"] = (np.eye(2), 0.5, [("unseen", 0, 0.5)])
        rows = list(train.queries(clips, bank))
        self.assertEqual([r[0] for r in rows], ["P29_a", "P29_b", "P30_a"])
        left = train.unit(np.array([1, -1]))
        for i in (0, 1):
            np.testing.assert_allclose(rows[i][3], -left)
        np.testing.assert_allclose(rows[2][3], left)

    def test_fit_recovers_relative_coefficients(self):
        rng = np.random.default_rng(500)
        center = 10.0
        alpha = 0.25
        terms = (rng.normal(size=24), rng.normal(size=24), rng.integers(2, 20, size=24))
        mean, flank, width = terms
        target = (
            0.3
            + (mean - 0.4 * flank) * (width / center) ** alpha
            - 0.7 * np.abs(np.log(width / center))
        )
        model = train.fit([(terms, target)], center, alpha, ridge=0)
        self.assertAlmostEqual(model.contrast, 0.4)
        self.assertAlmostEqual(model.penalty, 0.7)
        np.testing.assert_allclose(model.score(*terms), target - 0.3)

    def test_valid_four_hz_samples(self):
        features = np.zeros((16, 65))
        features[:, 0] = np.arange(16)
        features[1, 1] = 1
        features[11, 2] = 2

        def read():
            raw = " ".join(map(str, features.ravel())).encode()
            return data.sample(raw)

        frames, duration = read()
        self.assertEqual(duration, 16 / 15)
        self.assertEqual(frames.shape, (5, 64))
        np.testing.assert_array_equal(
            frames[:, :2], [[1, 0], [1, 0], [0, 1], [0, 1], [0, 1]]
        )
        features[2, 0] = 0
        with self.assertRaisesRegex(ValueError, "frame numbers"):
            read()
