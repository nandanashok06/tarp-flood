import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2] / "src" / "calib"))
import numpy as np
from splits import make_splits, one_split

# no storm is both calibration and test
for cal, test in make_splits(35, 27, 8, np.random.default_rng(1)):
    assert len(cal) == 27 and len(test) == 8
    assert not set(cal) & set(test)

# too few storms for alpha 0.05: deferral counts as full refusal
zero = np.zeros((20, 2))
tabs = [zero, zero, zero]
got = one_split(zero, tabs, np.arange(10), np.arange(10, 18), 0.05)
assert got.tolist() == [0, 1, 0, 1]

print("all C4 tests passed")
