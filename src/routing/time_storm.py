"""Speed check on one development storm, using stand-in trips. Writes nothing."""
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

sys.path.append(str(Path(__file__).resolve().parent))
from crossing import TOL_M
from router import Router, margin_grid
from run import table

N_TRIPS = 100

mode = sys.argv[1] if len(sys.argv) > 1 else "fake"
folder = Path({"fake": "data/fake", "real": "data/processed"}[mode])
cfg = yaml.safe_load(open("configs/main.yaml"))
margins, limit = margin_grid(cfg), cfg["flood_threshold_m"]
m_per_min = cfg["speed_kmh"] * 1000 / 60
cap_m = cfg["route_cap_minutes"] * m_per_min

edges = pd.read_parquet(folder / "edges.parquet")
segments = pd.read_parquet(folder / "segments.parquet")
segments = segments[segments.seg_id.isin(np.union1d(edges.u, edges.v))].sort_values("seg_id")
router = Router(segments.seg_id, segments.length_m, edges.u, edges.v)

# the development storm with the most flooded street-hours (hardest to route)
events = pd.read_parquet(folder / "events.parquet")
dev = [int(e) for e in events.event_id[events.split == "dev"]]
wet = pd.read_parquet(folder / "depth.parquet", columns=["event_id"],
                      filters=[("event_id", "in", dev), ("depth_m", ">=", limit)])
storm = int(wet.event_id.value_counts().idxmax())
d = table(folder / "depth.parquet", "depth_m", storm, "time", router.ids).to_numpy()

rng = np.random.default_rng(cfg["global_seed"])
everything = np.ones(len(router.ids), bool)
seconds, served, tries = [], 0, 0
while len(seconds) < N_TRIPS:
    tries += 1
    assert tries < 100_000, "could not sample trips"
    o, dest = rng.choice(len(router.ids), 2, replace=False)
    now = d[rng.integers(2, len(d) - 2)]
    if now[o] >= limit - TOL_M:
        continue
    dry = router.shortest(o, dest, everything, cap_m)
    if dry is None:
        continue
    minutes = router.length[dry].sum() / m_per_min
    if not cfg["trip_min_minutes"] <= minutes <= cfg["trip_max_minutes"]:
        continue
    started = time.perf_counter()
    found = router.ladder(router.ids[o], router.ids[dest], now, margins, limit, cap_m)
    seconds.append(time.perf_counter() - started)
    served += bool(found)

total = (cfg["trips_dev"] * len(dev) + cfg["trips_eval"] * (len(events) - len(dev))) * 2
print("storm", storm, "| streets", len(router.ids), "| trips timed", N_TRIPS)
print("trips with at least one route:", served)
print(f"per trip: mean {np.mean(seconds) * 1000:.0f} ms, worst {max(seconds) * 1000:.0f} ms")
print(f"all {total} trips: about {np.mean(seconds) * total / 60:.0f} minutes")
