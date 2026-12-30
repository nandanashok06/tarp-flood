"""Hand tests for B1, taken from the implementation plan."""
import sys
import unittest
from pathlib import Path
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "src" / "routing"))
from crossing import crosses, depth_on_entry, entry_seconds

CFG = yaml.safe_load(open(ROOT / "configs" / "main.yaml"))
SPEED, LIMIT = CFG["speed_kmh"], CFG["flood_threshold_m"]


class TestCrossing(unittest.TestCase):
    def test_half_past_is_crossing(self):
        d = depth_on_entry([[0.18], [0.24]], [1800])
        self.assertAlmostEqual(d[0], 0.21)
        self.assertGreaterEqual(d[0], LIMIT)

    def test_thirty_seconds_is_not_crossing(self):
        d = depth_on_entry([[0.19], [0.25]], [30])
        self.assertAlmostEqual(d[0], 0.1905)
        self.assertLess(d[0], LIMIT)

    def test_exactly_threshold_is_crossing(self):
        self.assertTrue(crosses([[0.20]], [50], SPEED, LIMIT))

    def test_interpolated_threshold_is_crossing(self):
        # 300 s first street, so the second is entered at 300 s: 0.19 + 0.12 / 12 = 0.20
        depths = [[0.0, 0.19], [0.0, 0.31]]
        self.assertTrue(crosses(depths, [2500, 50], SPEED, LIMIT))

    def test_entry_times(self):
        np.testing.assert_allclose(entry_seconds([50] * 5, SPEED), [0, 6, 12, 18, 24])

    def test_past_record_end_is_an_error(self):
        with self.assertRaises(ValueError):
            depth_on_entry([[0.1]], [60])


if __name__ == "__main__":
    unittest.main()
