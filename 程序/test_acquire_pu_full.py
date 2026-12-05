import unittest
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import acquire_pu_full as acquisition


class PaderbornTimestampTest(unittest.TestCase):
    def test_median_rate_ignores_short_timestamp_bursts_but_logs_them(self):
        intervals = np.array([1 / 64000] * 9 + [1 / 234000], dtype=np.float64)
        stats = acquisition._timestamp_stats(np.r_[0, np.cumsum(intervals)])
        self.assertAlmostEqual(stats["robust_rate_hz"], 64000)
        self.assertGreater(stats["endpoint_rate_hz"], 66000)
        self.assertEqual(stats["nonmedian_interval_fraction"], .1)

    def test_timestamp_vector_must_be_finite_and_monotonic(self):
        with self.assertRaisesRegex(RuntimeError, "strictly increasing"):
            acquisition._timestamp_stats(np.array([0, 1, 1], dtype=np.float64))
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            acquisition._timestamp_stats(np.array([0, np.nan, 2], dtype=np.float64))

    def test_replacing_a_partial_bearing_drops_stale_records_only_for_that_bearing(self):
        with tempfile.TemporaryDirectory() as temporary:
            manifest = Path(temporary) / "records.json"
            old_manifest = acquisition.MANIFEST
            self.addCleanup(setattr, acquisition, "MANIFEST", old_manifest)
            acquisition.MANIFEST = manifest
            manifest.write_text(json.dumps([
                {"id": "K001-old", "bearing": "K001", "condition": "N09_M07_F10", "trial": 1},
                {"id": "KA08-bad-old", "bearing": "KA08", "condition": "N09_M07_F10", "trial": 1},
            ]), encoding="utf-8")
            acquisition.update_records([
                {"id": "KA08-good", "bearing": "KA08", "condition": "N09_M07_F10", "trial": 2},
            ], bearing="KA08")
            rows = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual({row["id"] for row in rows}, {"K001-old", "KA08-good"})

    def test_ka08_profile_ar_alias_is_accepted_only_for_documented_outer_ring(self):
        ka08_text = "Bearing: KA08\nComponent AR\nDamage occurrence\n"
        with patch.object(acquisition.subprocess, "run", return_value=SimpleNamespace(stdout=ka08_text)):
            self.assertEqual(acquisition.profile_text(Path("KA08.pdf"), "KA08"), ka08_text)
        ka07_text = "Bearing: KA07\nComponent AR\nDamage occurrence\n"
        with patch.object(acquisition.subprocess, "run", return_value=SimpleNamespace(stdout=ka07_text)):
            with self.assertRaisesRegex(RuntimeError, "KA07 lacks OR"):
                acquisition.profile_text(Path("KA07.pdf"), "KA07")
        ki14_text = "Bearing: KI14\nComponent IR OR\nDamage occurrence\n"
        with patch.object(acquisition.subprocess, "run", return_value=SimpleNamespace(stdout=ki14_text)):
            self.assertEqual(acquisition.profile_text(Path("KI14.pdf"), "KI14"), ki14_text)
        self.assertEqual(acquisition.BEARINGS["KI14"]["label"], "combined_fault")


if __name__ == "__main__":
    unittest.main()
