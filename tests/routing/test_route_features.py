"""B4 and B6: route features must not use anything after departure."""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[2] / "src" / "routing"))
from route_features import NAMES, context, route_features, smoother


class TestRouteFeatures(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2026)
        self.depth = rng.uniform(0, 0.3, (10, 6))
        self.pred1, self.pred2 = rng.uniform(0, 0.3, (10, 6)), rng.uniform(0, 0.3, (10, 6))
        self.smooth = smoother(np.arange(6) * 50.0, np.zeros(6))

    def build(self, depth, pred1, pred2, t=5):
        ctx = context(depth, pred1, pred2, t, self.smooth)
        values = route_features(ctx, [0, 1, 2], 150.0, 100.0, 20, 0.20)
        return ctx["risk"], dict(zip(NAMES, values))

    def test_future_does_not_matter(self):
        risk, before = self.build(self.depth, self.pred1, self.pred2)
        depth, pred1, pred2 = self.depth.copy(), self.pred1.copy(), self.pred2.copy()
        depth[6:] += 9    # true depth after departure
        pred1[6:] += 9    # forecasts issued after departure
        pred2[6:] += 9
        risk_after, after = self.build(depth, pred1, pred2)
        self.assertEqual(before, after)
        np.testing.assert_array_equal(risk, risk_after)

    def test_tracking_error_by_hand(self):
        _, f = self.build(self.depth, self.pred1, self.pred2)
        self.assertAlmostEqual(f["f_trk_err1_max"], (self.depth[5] - self.pred1[4])[:3].max())
        self.assertAlmostEqual(f["f_trk_err2_max"], (self.depth[5] - self.pred2[3])[:3].max())
        self.assertAlmostEqual(f["f_base_length_ratio"], 1.5)

    def test_smoothing_keeps_a_flat_field_flat(self):
        np.testing.assert_allclose(self.smooth @ np.ones(6), 1.0)

    def test_needs_two_hours_before(self):
        with self.assertRaises(ValueError):
            context(self.depth, self.pred1, self.pred2, 1, self.smooth)


if __name__ == "__main__":
    unittest.main()
