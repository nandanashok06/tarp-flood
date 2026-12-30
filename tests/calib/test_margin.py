import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2] / "src" / "calib"))
import pandas as pd
from margin import loss_tables

# one storm, two trips. Trip 2 has no route at all.
trips = pd.DataFrame({"trip_id": [1, 2], "event_id": [7, 7]})
cands = pd.DataFrame({"trip_id": [1, 1], "j_first": [0, 10], "j_last": [9, 20],
                      "crosses": [True, False]})
loss, refusal = loss_tables(trips, cands)

assert loss.loc[7, 9] == 0.5      # trip 1 floods, trip 2 refused
assert loss.loc[7, 10] == 0.0     # trip 1 switches to a dry route
assert refusal.loc[7, 20] == 0.5  # only trip 2 refused
assert refusal.loc[7, 21] == 1.0  # both refused

print("all C3 tests passed")