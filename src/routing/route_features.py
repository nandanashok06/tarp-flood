"""B4: features of one candidate route, ported from stage1c.py feats().

Left out on purpose: the four bias-correction features (b1, b2 mean and max).
Changed for real streets:
  n / n_dry          -> route length / dry shortest length
  grid Gaussian (2 cells of 50 m) -> Gaussian of 100 m over street midpoints
Everything is computed from data known at the departure hour t.
"""
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

SMOOTH_M, TRUNCATE = 100.0, 4.0
WET_M = 0.03  # same as stage1c.py
BASE = ["n_seg", "length_ratio", "risk_max", "risk_mean", "risk_top3", "near_02", "near_05",
        "near_10", "exp_sum", "now_max", "now_mean", "margin_index", "pred_rise_1h",
        "pred_rise_2h"]
TRK = ["err1_wet_mean", "err2_wet_mean", "err1_max", "err2_max", "rise_max", "rise_mean"]
TIM = ["hour", "wet_streets", "wet_change"]
NAMES = ([f"f_base_{n}" for n in BASE] + [f"f_trk_{n}" for n in TRK]
         + [f"f_tim_{n}" for n in TIM])


def smoother(x, y):
    """Street-by-street Gaussian weights, each row adds up to 1."""
    pts = np.c_[x, y].astype(float)
    tree = cKDTree(pts)
    near = tree.sparse_distance_matrix(tree, TRUNCATE * SMOOTH_M, output_type="ndarray")
    weight = np.exp(-0.5 * (near["v"] / SMOOTH_M) ** 2)
    m = sp.csr_matrix((weight, (near["i"], near["j"])), shape=(len(pts), len(pts)))
    return sp.diags(1 / np.asarray(m.sum(axis=1)).ravel()) @ m


def context(depth, pred1, pred2, t, smooth):
    """Street values shared by all trips leaving at hour t.

    depth[s] is depth at hour s. predK[s] is the forecast issued at hour s, K hours ahead.
    """
    if t < 2:
        raise ValueError("need two hours of record before departure")
    now = depth[t]
    ctx = {"t": t, "now": now, "ahead1": pred1[t], "ahead2": pred2[t],
           "err1": now - pred1[t - 1],  # depth now minus what was predicted for now
           "err2": now - pred2[t - 2],
           "rise": smooth @ np.maximum(0, now - depth[t - 1]),
           "wet": int((now > WET_M).sum())}
    ctx["wet_change"] = ctx["wet"] - int((depth[t - 1] > WET_M).sum())
    ctx["risk"] = np.maximum.reduce([now, ctx["ahead1"], ctx["ahead2"]])
    if any(np.isnan(ctx[k]).any() for k in ("risk", "err1", "err2", "rise")):
        raise ValueError("missing depth or forecast at this departure hour")
    return ctx


def route_features(ctx, at, length_m, dry_len_m, margin_index, threshold_m):
    """Values in the order of NAMES for the streets at positions `at`."""
    risk, now = ctx["risk"][at], ctx["now"][at]
    wet = now > WET_M
    err1, err2, rise = ctx["err1"][at], ctx["err2"][at], ctx["rise"][at]
    base = [len(at), length_m / dry_len_m, risk.max(), risk.mean(), np.sort(risk)[::-1][:3].mean(),
            (risk >= threshold_m - 0.02).sum(), (risk >= threshold_m - 0.05).sum(),
            (risk >= threshold_m - 0.10).sum(), np.exp((risk - threshold_m) / 0.03).sum(),
            now.max(), now.mean(), margin_index,
            (ctx["ahead1"][at] - now).max(), (ctx["ahead2"][at] - now).max()]
    trk = [err1[wet].mean() if wet.any() else 0.0, err2[wet].mean() if wet.any() else 0.0,
           err1.max(), err2.max(), rise.max(), rise.mean()]
    tim = [ctx["t"], ctx["wet"], ctx["wet_change"]]
    return [float(v) for v in base + trk + tim]
