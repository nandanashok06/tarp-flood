"""C4: repeat calibration over random storm splits, bootstrap the intervals,
and write results.csv.
python src/calib/splits.py fake
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from calibrate import calibrate, make_monotone
from certificate import fit, out_of_fold, build_chain, REFUSE_ALL, ALPHAS, SEED

N_SPLITS, N_BOOT = 200, 1000
N_TEST, SIZES = 8, [10, 15, 20, 27]

def storm_tables(trips, cands, score, settings):
    """Per storm and setting: share sent into deep water, share refused,
    and extra metres (averaged over all requested trips)."""
    jm = np.array([s[0] for s in settings])
    tau = np.array([s[1] for s in settings])
    row = {t: i for i, t in enumerate(trips.trip_id)}
    dry = trips.dry_len_m.to_numpy()
    crossed = np.zeros((len(trips), len(settings)))
    refused = np.ones((len(trips), len(settings)))
    extra = np.zeros((len(trips), len(settings)))
    data = cands.assign(score=score).sort_values(["trip_id", "cand_id"])
    for trip, g in data.groupby("trip_id"):
        i = row[trip]
        ok = (g.j_last.to_numpy()[:, None] >= jm) & (g.score.to_numpy()[:, None] <= tau)
        served = ok.any(axis=0)
        first = ok.argmax(axis=0)
        crossed[i] = served & g.crosses.to_numpy()[first]
        refused[i] = ~served
        extra[i] = np.where(served, g.length_m.to_numpy()[first] - dry[i], 0)
    storms = trips.event_id.to_numpy()
    by_storm = lambda a: pd.DataFrame(a).groupby(storms).mean()
    return by_storm(crossed), by_storm(refused), by_storm(extra)

def make_splits(storms, size, n_test, rng):
    """Random (calibration, test) storm positions that never overlap."""
    out = []
    for _ in range(N_SPLITS):
        order = rng.permutation(storms)
        out.append((order[n_test:n_test + size], order[:n_test]))
    return out

def one_split(curves, tabs, cal, test, alpha):
    """Returns crossed, refused, extra, deferred for one split.
    A deferral counts as refusing every trip."""
    k = calibrate(curves[cal], alpha)
    refuse_all = curves.shape[1] - 1
    if k is None or (k == refuse_all and tabs[1][test, k].min() == 1):
        return np.array([0.0, 1.0, 0.0, 1.0])
    return np.array([t[test, k].mean() for t in tabs] + [0.0])

def summarise(tabs, splits, alpha, rng):
    curves = make_monotone(tabs[0])
    runs = np.array([one_split(curves, tabs, c, t, alpha) for c, t in splits])
    mdr, refusal, extra, defer = runs.mean(axis=0)
    boot = []
    for b in range(N_BOOT):
        cal, test = splits[b % len(splits)]
        # resample storms inside each side, so the sides never share a storm
        boot.append(one_split(curves, tabs, rng.choice(cal, len(cal)),
                              rng.choice(test, len(test)), alpha)[:2])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    served = 1 - refusal
    return dict(mdr=mdr, mdr_lo=lo[0], mdr_hi=hi[0],
                sdr=mdr / served if served > 0 else 0.0,
                refusal=refusal, refusal_lo=lo[1], refusal_hi=hi[1],
                detour_m=extra / served if served > 0 else 0.0,
                defer_rate=defer)

def main(mode):
    folder = Path({"fake": "data/fake", "real": "data/processed"}[mode])
    trips = pd.read_parquet(folder / "trips.parquet")
    cands = pd.read_parquet(folder / "candidates.parquet")
    events = pd.read_parquet(folder / "events.parquet")

    dev = events.event_id[events.split == "dev"]
    dev_trips = trips[trips.event_id.isin(dev)]
    dev_cands = cands[cands.trip_id.isin(dev_trips.trip_id)]
    dev_score = out_of_fold(dev_cands)
    chain = build_chain(dev_trips, dev_cands, dev_score)

    if mode == "fake":
        use = trips[~trips.event_id.isin(dev)]
        use_cands = cands[cands.trip_id.isin(use.trip_id)]
        score = fit(dev_cands)(use_cands)
        n_test, sizes = N_TEST, SIZES
    else:  # smoke test on development storms only: NOT results
        use, use_cands, score = dev_trips, dev_cands, dev_score
        n_test, sizes = 2, [7]

    methods = {
        "margin": (np.zeros(len(use_cands)), [(j, 1.0) for j in range(61)] + [REFUSE_ALL]),
        "craft": (score, chain),
    }
    rows = []
    for cls, group in use.groupby("class"):
        keep = use_cands.trip_id.isin(group.trip_id).to_numpy()
        for method, (s, settings) in methods.items():
            full = storm_tables(group, use_cands[keep], s[keep], settings)
            for storms_set in ["all", "no_5_31"]:
                drop = [5, 31] if storms_set == "no_5_31" else []
                wanted = ~full[0].index.isin(drop)
                tabs = [t.to_numpy()[wanted] for t in full]
                n = wanted.sum()
                for size in sorted({min(x, n - n_test) for x in sizes}):
                    # same seed, so both methods get the same splits
                    rng = np.random.default_rng([SEED, size])
                    splits = make_splits(n, size, n_test, rng)
                    for alpha in ALPHAS:
                        r = summarise(tabs, splits, alpha, rng)
                        rows.append({"class": cls, "method": method, "alpha": alpha,
                                     "n_cal": size, "storms": storms_set, **r})
    out = pd.DataFrame(rows)
    out.to_csv(folder / "results.csv", index=False)
    show = out[(out.storms == "all") & (out.n_cal == out.n_cal.max())]
    print(show[["class", "method", "alpha", "mdr", "refusal", "defer_rate"]]
          .round(3).to_string(index=False))
    print("saved", folder / "results.csv", len(out), "rows")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fake")
