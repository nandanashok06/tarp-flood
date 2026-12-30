import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2] / "src" / "calib"))
import numpy as np
import pandas as pd
from certificate import tables, build_chain, REFUSE_ALL

# one storm, one trip, two routes: the short one floods
trips = pd.DataFrame({"trip_id": [1], "event_id": [7]})
cands = pd.DataFrame({"trip_id": [1, 1], "cand_id": [0, 1], "j_last": [20, 40],
                      "crosses": [True, False]})
score = np.array([0.8, 0.1])

loss, refusal = tables(trips, cands, score, [(0, 1.0), (0, 0.5), (30, 1.0), (0, 0.05)])
assert loss.loc[7].tolist() == [1, 0, 0, 0]
assert refusal.loc[7].tolist() == [0, 0, 0, 1]

chain = build_chain(trips, cands, score)
assert chain[-1] == REFUSE_ALL
for (j1, t1), (j2, t2) in zip(chain[:-2], chain[1:-1]):
    assert j2 >= j1 and t2 <= t1   # only gets stricter

print("all C1 tests passed")
