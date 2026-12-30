"""B6: changing the future must not change the model inputs."""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[2] / "src" / "predict"))
from features import neighbours, storm_features


class TestNoFutureData(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2026)
        self.depth = rng.uniform(0, 0.5, (10, 5))
        self.rain, self.tide = rng.uniform(0, 5, 10), rng.uniform(-1, 1, 10)
        self.static = rng.uniform(0, 1, (5, 3))
        # streets 7-9-12 in a line, 20 and 31 have no neighbour
        self.adj = neighbours([7, 9, 12, 20, 31], [7, 9], [9, 12])

    def build(self, depth, rain, tide):
        return storm_features(depth, rain, tide, self.static, self.adj, 1)

    def test_future_does_not_matter(self):
        before = self.build(self.depth, self.rain, self.tide)
        t = 5
        depth, rain, tide = self.depth.copy(), self.rain.copy(), self.tide.copy()
        depth[t + 1:] += 9
        rain[t + 1:] += 9
        tide[t + 1:] += 9
        after = self.build(depth, rain, tide)
        np.testing.assert_array_equal(before[:t + 1], after[:t + 1])

    def test_neighbour_depths(self):
        X = self.build(self.depth, self.rain, self.tide)
        d = self.depth[3].astype(np.float32)
        np.testing.assert_allclose(X[3, :, 10], [d[1], (d[0] + d[2]) / 2, d[1], d[3], d[4]],
                                   rtol=1e-6)
        np.testing.assert_allclose(X[3, :, 11], [d[1], max(d[0], d[2]), d[1], d[3], d[4]])


if __name__ == "__main__":
    unittest.main()
