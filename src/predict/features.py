"""B3 inputs. Row t uses only data from hour t or earlier."""
import numpy as np
import scipy.sparse as sp

NAMES = ["depth", "depth_change_1h", "rain_1h", "rain_3h", "rain_6h", "tide", "tide_change_3h",
         "elev", "twi", "dtw", "nb_mean", "nb_max", "lead_h"]


def neighbours(seg_ids, u, v):
    """Street-by-street matrix: 1 where two streets touch."""
    pos = {int(s): i for i, s in enumerate(seg_ids)}
    a = np.array([pos[int(s)] for s in u])
    b = np.array([pos[int(s)] for s in v])
    n = len(pos)
    m = sp.csr_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(n, n))
    m.data[:] = 1
    return m


def storm_features(depth, rain, tide, static, adj, lead):
    """depth: hours x streets. Returns hours x streets x features (float32)."""
    hours, streets = depth.shape
    X = np.empty((hours, streets, len(NAMES)), np.float32)
    degree = np.asarray(adj.sum(axis=1)).ravel()
    for t in range(hours):
        now = depth[t]
        nb_mean = np.where(degree > 0, adj @ now / np.maximum(degree, 1), now)
        nb_max = now.copy()  # a street with no neighbour keeps its own depth
        has = degree > 0
        nb_max[has] = np.maximum.reduceat(now[adj.indices], adj.indptr[:-1][has])
        X[t, :, 0] = now
        X[t, :, 1] = now - depth[max(t - 1, 0)]
        X[t, :, 2] = rain[t]
        X[t, :, 3] = rain[max(t - 2, 0):t + 1].sum()
        X[t, :, 4] = rain[max(t - 5, 0):t + 1].sum()
        X[t, :, 5] = tide[t]
        X[t, :, 6] = tide[t] - tide[max(t - 3, 0)]
        X[t, :, 7:10] = static
        X[t, :, 10] = nb_mean
        X[t, :, 11] = nb_max
        X[t, :, 12] = lead
    return X
