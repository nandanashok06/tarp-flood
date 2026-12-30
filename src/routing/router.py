"""B2: shortest safe route at every safety margin."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

TOL_M = 1e-9


def margin_grid(cfg):
    n = round((cfg["margin_max_m"] - cfg["margin_min_m"]) / cfg["margin_step_m"]) + 1
    return cfg["margin_min_m"] + cfg["margin_step_m"] * np.arange(n)


def removed_from(risk, margins, threshold_m):
    """Per street: first margin position j where risk + margin reaches the threshold."""
    if np.isnan(risk).any():
        raise ValueError("risk has missing values")
    return np.searchsorted(margins, threshold_m - TOL_M - risk)


class Router:
    def __init__(self, seg_ids, lengths_m, u, v):
        self.ids = np.asarray(seg_ids)
        self.length = np.asarray(lengths_m, float)
        self.pos = {int(s): i for i, s in enumerate(self.ids)}
        a = np.array([self.pos[int(s)] for s in u])
        b = np.array([self.pos[int(s)] for s in v])
        both = np.concatenate([np.c_[a, b], np.c_[b, a]])  # streets are two-way
        self.src, self.dst = np.unique(both, axis=0).T

    def shortest(self, o, d, is_open, cap_m):
        """Positions from o to d using open streets only, or None."""
        if not (is_open[o] and is_open[d]):
            return None
        keep = is_open[self.src] & is_open[self.dst]
        n = len(self.ids)
        graph = sp.csr_matrix(
            (self.length[self.dst[keep]], (self.src[keep], self.dst[keep])), shape=(n, n))
        dist, pred = dijkstra(graph, indices=o, return_predecessors=True, limit=cap_m)
        if not np.isfinite(dist[d]) or self.length[o] + dist[d] > cap_m:
            return None
        path = [d]
        while path[-1] != o:
            path.append(int(pred[path[-1]]))
        return path[::-1]

    def ladder(self, origin, dest, risk, margins, threshold_m, cap_m):
        """List of (j_first, j_last, route). Positions not covered mean refused.

        Stricter margins only remove streets, so a shortest route stays shortest
        until one of its own streets is removed. We only search again then.
        """
        o, d = self.pos[int(origin)], self.pos[int(dest)]
        gone = removed_from(risk, margins, threshold_m)
        found, j = [], 0
        while j < len(margins):
            path = self.shortest(o, d, gone > j, cap_m)
            if path is None:
                break
            nxt = min(int(gone[path].min()), len(margins))
            found.append((j, nxt - 1, self.ids[path].tolist()))
            j = nxt
        return found
