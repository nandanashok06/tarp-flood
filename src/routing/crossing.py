"""B1: does a car meet deep water on a route?"""
import numpy as np

TOL_M = 1e-9  # so rounding error cannot turn exactly 0.20 into 0.19999999


def entry_seconds(lengths_m, speed_kmh):
    """Seconds after departure at which the car enters each street."""
    seconds = np.asarray(lengths_m, float) * 3.6 / speed_kmh
    return np.concatenate(([0.0], np.cumsum(seconds)[:-1]))


def depth_on_entry(depths, entry_s):
    """depths[h, i] = depth on the i-th route street, h whole hours after departure."""
    depths = np.asarray(depths, float)
    hours = np.asarray(entry_s, float) / 3600
    lo = np.floor(hours).astype(int)
    frac = hours - lo
    hi = lo + (frac > 0)
    if hi.max() >= len(depths):
        raise ValueError("route runs past the end of the depth record")
    i = np.arange(depths.shape[1])
    return depths[lo, i] + frac * (depths[hi, i] - depths[lo, i])


def crosses(depths, lengths_m, speed_kmh, threshold_m):
    """True if any street is at or above the threshold when the car enters it."""
    d = depth_on_entry(depths, entry_seconds(lengths_m, speed_kmh))
    if np.isnan(d).any():
        raise ValueError("missing depth on the route")
    return bool((d >= threshold_m - TOL_M).any())
