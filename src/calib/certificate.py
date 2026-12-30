"""C1: certificate (predicts if a route floods) and chain of caution settings.
python src/calib/certificate.py fake
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from calibrate import calibrate

JM = np.arange(0, 61, 3)                                # margin positions
TAU = np.exp(np.linspace(np.log(1.0), np.log(2e-3), 14))  # risk limits
REFUSE_ALL = (999, -1.0)
ALPHAS = [0.05, 0.10, 0.15]
SEED = 2026

def fit(cands):
    cols = [c for c in cands.columns if c.startswith("f_")]
    model = HistGradientBoostingClassifier(
        max_iter=250, learning_rate=0.06, max_leaf_nodes=15,
        l2_regularization=1.0, min_samples_leaf=40, random_state=SEED)
    model.fit(cands[cols].to_numpy(), cands.crosses.to_numpy())
    return lambda c: model.predict_proba(c[cols].to_numpy())[:, 1]

def out_of_fold(cands):
    """Score each storm with a model trained on the other storms."""
    score = np.zeros(len(cands))
    for storm in sorted(cands.event_id.unique()):
        held = (cands.event_id == storm).to_numpy()
        score[held] = fit(cands[~held])(cands[held])
    return score

def tables(trips, cands, score, settings):
    """Two tables (storm x setting): share of requested trips sent into
    deep water, and share refused. A setting is (margin position, tau):
    issue the first route that survives the margin and has score <= tau."""
    jm = np.array([s[0] for s in settings])
    tau = np.array([s[1] for s in settings])
    row = {t: i for i, t in enumerate(trips.trip_id)}
    crossed = np.zeros((len(trips), len(settings)))
    refused = np.ones((len(trips), len(settings)))
    data = cands.assign(score=score).sort_values(["trip_id", "cand_id"])
    for trip, g in data.groupby("trip_id"):
        ok = (g.j_last.to_numpy()[:, None] >= jm) & (g.score.to_numpy()[:, None] <= tau)
        served = ok.any(axis=0)
        first = ok.argmax(axis=0)
        crossed[row[trip]] = served & g.crosses.to_numpy()[first]
        refused[row[trip]] = ~served
    storms = trips.event_id.to_numpy()
    by_storm = lambda a: pd.DataFrame(a).groupby(storms).mean()
    return by_storm(crossed), by_storm(refused)

def build_chain(trips, cands, score):
    """Greedy chain: each step makes the margin OR tau one notch stricter,
    taking the most risk reduction per extra refusal. Ends in refuse all."""
    pairs = [(j, t) for j in JM for t in TAU]
    loss, refusal = tables(trips, cands, score, pairs)
    weight = trips.groupby("event_id").size().sort_index().to_numpy()[:, None]
    R = ((loss.to_numpy() * weight).sum(0) / weight.sum()).reshape(len(JM), len(TAU))
    F = ((refusal.to_numpy() * weight).sum(0) / weight.sum()).reshape(len(JM), len(TAU))
    a = b = 0
    chain = [(JM[0], TAU[0])]
    while (a, b) != (len(JM) - 1, len(TAU) - 1):
        opts = [o for o in ((a + 1, b), (a, b + 1)) if o[0] < len(JM) and o[1] < len(TAU)]
        if all(R[a, b] - R[o] <= 0 for o in opts):
            a, b = min(opts, key=lambda o: F[o])
        else:
            a, b = max(opts, key=lambda o: (R[a, b] - R[o]) / max(F[o] - F[a, b], 1e-3))
        chain.append((JM[a], TAU[b]))
    return chain + [REFUSE_ALL]

def main(mode):
    folder = Path({"fake": "data/fake", "real": "data/processed"}[mode])
    trips = pd.read_parquet(folder / "trips.parquet")
    cands = pd.read_parquet(folder / "candidates.parquet")
    events = pd.read_parquet(folder / "events.parquet")

    dev = events.event_id[events.split == "dev"]
    dev_trips = trips[trips.event_id.isin(dev)]
    dev_cands = cands[cands.trip_id.isin(dev_trips.trip_id)]
    print("training on", dev_trips.event_id.nunique(), "development storms...")
    dev_score = out_of_fold(dev_cands)
    chain = build_chain(dev_trips, dev_cands, dev_score)
    print("chain length", len(chain))

    if mode == "fake":
        cal_trips = trips[~trips.event_id.isin(dev)]
        cal_cands = cands[cands.trip_id.isin(cal_trips.trip_id)]
        score = fit(dev_cands)(cal_cands)
    else:  # development storms only until we pre-register
        cal_trips, cal_cands, score = dev_trips, dev_cands, dev_score

    for cls, group in cal_trips.groupby("class"):
        keep = cal_cands.trip_id.isin(group.trip_id).to_numpy()
        loss, refusal = tables(group, cal_cands[keep], score[keep], chain)
        for alpha in ALPHAS:
            k = calibrate(loss.to_numpy(), alpha)
            if k is None:
                print(cls, "alpha", alpha, "-> refuse all (deferred)")
            else:
                print(cls, "alpha", alpha, "-> setting", k,
                      "refusal", round(refusal[k].mean(), 3))

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fake")
