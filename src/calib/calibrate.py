"""C2: pick how cautious to be.

losses: one row per calibration storm, one column per position,
columns ordered from least strict to most strict. Each value is 0 to 1.
"""
import numpy as np

def make_monotone(losses):
    """Raise values so a storm's loss never rises as we get stricter."""
    losses = np.asarray(losses, dtype=float)
    return np.maximum.accumulate(losses[..., ::-1], axis=-1)[..., ::-1]

def calibrate(losses, alpha):
    """Least strict position with (sum + 1) / (n + 1) <= alpha.
    Returns None if there is none: refuse all and report a deferral."""
    curves = make_monotone(losses)
    n = curves.shape[0]
    bound = (curves.sum(axis=0) + 1) / (n + 1)
    ok = np.flatnonzero(bound <= alpha + 1e-12)
    return int(ok[0]) if ok.size else None