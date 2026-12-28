"""C3: margin baseline. Calibrate the safety margin only.
python src/calib/margin.py fake
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from calibrate import calibrate

N_POS = 61
ALPHAS = [0.05, 0.10, 0.15]

def loss_tables(trips, cands):
    """Two tables (storm x position): share of requested trips sent into
    deep water, and share refused."""
    row = {t: i for i, t in enumerate(trips.trip_id)}
    crossed = np.zeros((len(trips), N_POS))
    refused = np.ones((len(trips), N_POS))
    for c in cands.itertuples():
        i, span = row[c.trip_id], slice(c.j_first, c.j_last + 1)
        crossed[i, span] = c.crosses
        refused[i, span] = 0
    storms = trips.event_id.to_numpy()
    by_storm = lambda a: pd.DataFrame(a).groupby(storms).mean()
    return by_storm(crossed), by_storm(refused)

def main(mode):
    folder = Path({"fake": "data/fake", "real": "data/processed"}[mode])
    trips = pd.read_parquet(folder / "trips.parquet")
    cands = pd.read_parquet(folder / "candidates.parquet")
    events = pd.read_parquet(folder / "events.parquet")

    # real data: development storms only until we pre-register
    split = "eval" if mode == "fake" else "dev"
    trips = trips[trips.event_id.isin(events.event_id[events.split == split])]
    cands = cands[cands.trip_id.isin(trips.trip_id)]

    for cls, group in trips.groupby("class"):
        loss, refusal = loss_tables(group, cands[cands.trip_id.isin(group.trip_id)])
        for alpha in ALPHAS:
            j = calibrate(loss.to_numpy(), alpha)
            if j is None:
                print(cls, "alpha", alpha, "-> refuse all (deferred)")
            else:
                margin = -0.10 + 0.005 * j
                print(cls, "alpha", alpha, "-> j", j, "margin", round(margin, 3),
                      "refusal", round(refusal[j].mean(), 3))

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fake")