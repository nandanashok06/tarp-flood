"""B2: the shortcut must match brute force at all 61 margins."""
import sys
import unittest
from pathlib import Path
import networkx as nx
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "src" / "routing"))
from router import Router, margin_grid, removed_from

CFG = yaml.safe_load(open(ROOT / "configs" / "main.yaml"))
MARGINS, LIMIT = margin_grid(CFG), CFG["flood_threshold_m"]


def brute(G, ids, length, o, d, risk, margin, cap):
    """Independent check with networkx: remove streets, then search."""
    H = G.subgraph([s for s, r in zip(ids, risk) if r + margin < LIMIT - 1e-9])
    if o not in H or d not in H:
        return None
    try:
        path = nx.shortest_path(H, o, d, weight=lambda a, b, _: length[b])
    except nx.NetworkXNoPath:
        return None
    return path if sum(length[s] for s in path) <= cap else None


class TestRouter(unittest.TestCase):
    def test_61_margins(self):
        self.assertEqual(len(MARGINS), 61)
        self.assertAlmostEqual(MARGINS[0], -0.10)
        self.assertAlmostEqual(MARGINS[-1], 0.20)

    def test_reaching_the_threshold_removes(self):
        self.assertEqual(removed_from(np.array([0.20]), MARGINS, LIMIT)[0], 20)  # margin 0

    def test_matches_brute_force(self):
        rng = np.random.default_rng(CFG["global_seed"])
        grid = nx.convert_node_labels_to_integers(nx.grid_2d_graph(8, 8))
        G = nx.relabel_nodes(grid, {i: 3 * i + 7 for i in grid})  # gaps in IDs
        ids = sorted(G.nodes)
        u, v = zip(*G.edges)
        routes_seen = refused_seen = 0
        for _ in range(100):
            lengths = rng.uniform(5, 50, len(ids))  # random, so no two routes tie
            risk = rng.uniform(0, 0.25, len(ids))
            length = dict(zip(ids, lengths))
            router = Router(ids, lengths, u, v)
            o, d = (int(s) for s in rng.choice(ids, 2, replace=False))
            cap = rng.uniform(200, 800)
            fast = [None] * len(MARGINS)
            for first, last, route in router.ladder(o, d, risk, MARGINS, LIMIT, cap):
                fast[first:last + 1] = [route] * (last - first + 1)
            for j, margin in enumerate(MARGINS):
                self.assertEqual(fast[j], brute(G, ids, length, o, d, risk, margin, cap))
                routes_seen += fast[j] is not None
                refused_seen += fast[j] is None
        self.assertGreater(routes_seen, 0)
        self.assertGreater(refused_seen, 0)


if __name__ == "__main__":
    unittest.main()
