import tempfile
import unittest
from pathlib import Path

from audit import (
    check_disjoint,
    clock,
    duration_stats,
    pilot,
    query_stats,
    read_file,
    source,
)


class AuditTests(unittest.TestCase):
    def test_aperture_boundaries(self):
        stats = duration_stats([2.5, 5, 5.01, 21])
        self.assertEqual(stats["context_5s"]["any_in_event_center_pct"], 25)
        self.assertEqual(stats["context_5s"]["ideal_center_pct"], 50)
        self.assertEqual(stats["context_21s"]["ideal_center_pct"], 100)
        self.assertEqual(stats["context_65s"]["any_in_event_center_pct"], 100)

    def test_per_query_cap_counts_instances(self):
        stats = query_stats([[[0, 1]], [[0, 1], [2, 3], [4, 5], [6, 7]]])
        self.assertEqual(stats["more_than_three"], 1)
        self.assertEqual(stats["top3_max_instance_recall_pct"], 80)

    def test_negative_sentinel_is_not_an_event(self):
        with self.assertRaises(ValueError):
            query_stats([[[0, 0]]])

    def test_disjoint_sources(self):
        check_disjoint({"train": {"x"}, "val": {"y"}})
        with self.assertRaisesRegex(ValueError, "share 1 source"):
            check_disjoint({"train": {"x", "z"}, "test": {"z"}})

    def test_sampling_is_by_source_and_stable(self):
        rows = [
            {"qid": i, "vid": f"{key}_{i}_{i + 1}"}
            for i, key in enumerate(["A_B", "C", "C", "A_B"])
        ]
        self.assertEqual(source(rows[0]), "A_B")
        subset = pilot(rows, 1)
        self.assertEqual(subset, pilot(rows[::-1], 1))
        self.assertEqual(len(subset), 2)
        self.assertEqual(len({source(row) for row in subset}), 1)

    def test_time_conversion(self):
        self.assertEqual(float(clock("01:02:03.45")), 3723.45)

    def test_bad_cache_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "qv.val.jsonl"
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                read_file(path.parent, path.name, False)
