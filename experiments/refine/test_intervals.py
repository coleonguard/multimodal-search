"""The compact result format preserves ordering, units, groups and score precision."""

import unittest

from prod.intervals import Hit, link_overlaps, pack, unpack


class Intervals(unittest.TestCase):
    def test_round_trip(self):
        hits = [
            Hit(0, 1200, 0.57),
            Hit(870, 2500, 0.550123456789, 1),
            Hit(2800, 3600, -0.2),
        ]
        self.assertEqual(unpack(pack(hits)), hits)
        self.assertEqual(unpack("[]"), [])

    def test_invalid_interval(self):
        for body in (
            "[[1,1,0]]",
            "[[-1,1,0.5]]",
            "[[false,10,0]]",
            "[[1,2,NaN]]",
            "[[1,2,0,1]]",
            "[[1,2,0,null]]",
            "[[1,2,0,0,1]]",
            "{}",
        ):
            with self.subTest(body=body), self.assertRaises((TypeError, ValueError)):
                unpack(body)

    def test_bad_alternate_or_nonfinite_score(self):
        for hit in (Hit(0, 1000, 1.0, 1), Hit(0, 1000, float("inf")), Hit(0, 1.5, 0.5)):
            with self.assertRaises(ValueError):
                pack([hit])

    def test_links_are_ranked_and_optional(self):
        original = [
            Hit(0, 4000, 0.8),
            Hit(5000, 8100, 0.75),
            Hit(6000, 7000, 0.6),
            Hit(3000, 5000, 0.55),
        ]
        linked = link_overlaps(original)
        self.assertEqual([h.related_to for h in linked], [None, None, 2, 1])
        self.assertEqual(unpack(pack(linked)), linked)
        self.assertTrue(all(h.related_to is None for h in original))
        self.assertEqual(link_overlaps(linked), linked)
        with self.assertRaises(ValueError):
            link_overlaps(original, 0)
