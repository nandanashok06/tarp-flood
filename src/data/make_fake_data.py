"""Fake city for building code. Nothing here is real."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

sys.path.append(str(Path(__file__).resolve().parents[1] / "common"))
from schema import check
from world import G, NN, build_world, simulate_event, Router, ladder_ext

CFG = yaml.safe_load(open("configs/main.yaml"))
OUT = Path("data/fake")
OUT.mkdir(parents=True, exist_ok=True)

N_EVENTS, HOURS, SEG_M = 64, 30, 50.0
THETA = CFG["flood_threshold_m"]
SEC_PER_SEG = SEG_M / (CFG["speed_kmh"] / 3.6)
TYPES = ["rain", "tide", "both"]

def save(df, name):
    check(df, name).to_parquet(OUT / f"{name}.parquet", index=False)

def crosses(route, now, nxt):
    frac = np.arange(len(route)) * SEC_PER_SEG / 3600
    depth = now[route] + (nxt[route] - now[route]) * frac
    return bool((depth >= THETA).any())

rng = np.random.default_rng(CFG["global_seed"])
world = build_world(0)
router = Router(world)
w = world["w"]
lows = np.where((w >= np.quantile(w, 0.35)) & (w <= np.quantile(w, 0.9)))[0]
highs = np.where(w <= np.quantile(w, 0.2))[0]
everywhere = np.ones(NN, bool)
seg = np.arange(NN)

save(pd.DataFrame({"seg_id": seg, "length_m": SEG_M,
                   "x": (seg // G) * SEG_M, "y": (seg % G) * SEG_M,
                   "elev": 3 - 2 * w, "twi": 5 + 5 * w, "dtw": 200 * (1 - w / w.max())}),
     "segments")
edges = pd.DataFrame({"u": world["src"], "v": world["dst"]})
save(edges[edges.u < edges.v], "edges")

# 20% dev storms inside each storm type
storm_type = [TYPES[i % 3] for i in range(N_EVENTS)]
dev = set()
for t in TYPES:
    ids = [i + 1 for i in range(N_EVENTS) if storm_type[i] == t]
    dev.update(rng.choice(ids, size=int(np.ceil(0.2 * len(ids))), replace=False).tolist())

events, depth, forcing, forecasts, trips, cands = [], [], [], [], [], []
trip_id = 0
for i in range(N_EVENTS):
    ev = i + 1
    d, eps = simulate_event(world, rng)
    times = pd.date_range("2000-01-01", periods=HOURS, freq="h") + pd.Timedelta(days=3 * i)
    split = "dev" if ev in dev else "eval"
    events.append((ev, times[0], times[-1], storm_type[i], split, True, ""))

    depth.append(pd.DataFrame({"event_id": ev, "time": np.repeat(times, NN),
                               "seg_id": np.tile(seg, HOURS), "depth_m": d.ravel()}))
    shape = np.exp(-0.5 * ((np.arange(HOURS) - 15) / 3.0) ** 2)
    peak = d.max()
    forcing.append(pd.DataFrame({"event_id": ev, "time": times,
                                 "rain_mm": 10 * peak * shape,
                                 "tide_m": 0.3 + 0.3 * np.sin(2 * np.pi * np.arange(HOURS) / 12.4)}))

    pred = {}
    for k in (1, 2):
        pred[k] = np.maximum(0, d[k:] - eps[k][k:])  # row t = forecast made at hour t
        n_t = HOURS - k
        forecasts.append(pd.DataFrame({"event_id": ev, "t_issue": np.repeat(times[:n_t], NN),
                                       "lead_h": k, "seg_id": np.tile(seg, n_t),
                                       "depth_pred": pred[k].ravel()}))

    n_trips = CFG["trips_dev"] if split == "dev" else CFG["trips_eval"]
    for _ in range(n_trips):
        while True:
            o, dd = int(rng.choice(lows)), int(rng.choice(highs))
            if abs(o // G - dd // G) + abs(o % G - dd % G) >= 20:
                break
        t0 = int(rng.integers(9, 22))
        trip_id += 1
        dry = router.route(o, dd, everywhere)
        trips.append((trip_id, ev, "P", o, dd, times[t0], len(dry) * SEG_M))
        if d[t0][o] >= THETA:
            continue  # flooded start: trip kept, no candidates, counts as refused

        risk = np.maximum.reduce([d[t0], pred[1][t0], pred[2][t0]])
        ladder = ladder_ext(router, o, dd, risk, world)  # 61 margins
        found = {}
        for j, route in enumerate(ladder):
            if route is None:
                continue
            key = tuple(int(s) for s in route)
            found.setdefault(key, [j, j])[1] = j
        for c, (key, (first, last)) in enumerate(found.items()):
            r = list(key)
            cands.append((trip_id, ev, c, first, last, r, len(r) * SEG_M,
                          crosses(r, d[t0], d[t0 + 1]),
                          len(r), risk[r].max(), risk[r].mean(), d[t0][r].max(), first))

save(pd.DataFrame(events, columns=["event_id", "start", "end", "storm_type", "split", "include", "reason"]), "events")
save(pd.concat(depth), "depth")
save(pd.concat(forcing), "forcing")
save(pd.concat(forecasts), "forecasts")
save(pd.DataFrame(trips, columns=["trip_id", "event_id", "class", "origin", "dest", "t0", "dry_len_m"]), "trips")
save(pd.DataFrame(cands, columns=["trip_id", "event_id", "cand_id", "j_first", "j_last", "route", "length_m", "crosses",
                                  "f_n_seg", "f_risk_max", "f_risk_mean", "f_now_max", "f_margin_index"]), "candidates")

print("events", len(events), "| dev", len(dev))
print("trips", len(trips), "| candidate routes", len(cands))
print("share of routes crossing:", round(np.mean([c[7] for c in cands]), 3))
for f in sorted(OUT.glob("*.parquet")):
    print(f.name, round(f.stat().st_size / 1e6, 1), "MB")
