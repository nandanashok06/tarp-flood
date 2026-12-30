import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2] / "src" / "calib"))
from calibrate import make_monotone, calibrate

# example from the plan
got = make_monotone([0.2, 0.3, 0.1, 0.1, 0, 0]).tolist()
assert got == [0.3, 0.3, 0.1, 0.1, 0.0, 0.0], got

# 9 perfect storms: (0 + 1) / 10 = 0.10, just allowed
assert calibrate([[0, 0]] * 9, 0.10) == 0
# 8 perfect storms: 1 / 9 is above 0.10, so refuse all
assert calibrate([[0, 0]] * 8, 0.10) is None
# the first two positions are too risky, the third is fine
assert calibrate([[1.0, 0.5, 0.0]] * 19, 0.05) == 2

print("all C2 tests passed")