"""Storm type, dev/eval split and event report."""
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

sys.path.append(str(Path(__file__).resolve().parents[1] / "common"))
from schema import check

P = Path("data/processed")
REPORT = Path("reports")
REPORT.mkdir(exist_ok=True)
CFG = yaml.safe_load(open("configs/main.yaml"))

events = pd.read_parquet(P / "events.parquet")
forcing = pd.read_parquet(P / "forcing.parquet")

# storm type uses ONLY rain and tide, never flood depth
f = forcing.groupby("event_id").agg(rain_total_mm=("rain_mm", "sum"), tide_peak_m=("tide_m", "max"))
wet = f.rain_total_mm >= f.rain_total_mm.median()
high = f.tide_peak_m >= f.tide_peak_m.median()
f["storm_type"] = np.select([wet & high, wet, high], ["both", "rain", "tide"], "mild")
events["storm_type"] = events.event_id.map(f.storm_type)

# 20% development storms, shared fairly between the types
n_dev = math.ceil(0.2 * len(events))
share = events.storm_type.value_counts().sort_index() * n_dev / len(events)
take = np.floor(share).astype(int)
extra = (share - take).sort_values(ascending=False, kind="stable").index[: n_dev - take.sum()]
take[extra] += 1

rng = np.random.default_rng(CFG["global_seed"])
dev = []
for name in take.index:
    ids = np.sort(events.event_id[events.storm_type == name].to_numpy())
    dev += rng.choice(ids, size=take[name], replace=False).tolist()
events["split"] = np.where(events.event_id.isin(dev), "dev", "eval")
check(events, "events").to_parquet(P / "events.parquet", index=False)

# report (flood columns are for the record only)
depth = pd.read_parquet(P / "depth.parquet", columns=["event_id", "seg_id", "depth_m"])
peak = depth.groupby(["event_id", "seg_id"]).depth_m.max()
flood = pd.DataFrame({"max_depth_m": peak.groupby("event_id").max(),
                      "streets_ge_020": (peak >= CFG["flood_threshold_m"]).groupby("event_id").sum()})
rep = events.merge(f.drop(columns="storm_type"), left_on="event_id", right_index=True)
rep = rep.merge(flood, left_on="event_id", right_index=True)
rep.to_csv(REPORT / "event_manifest.csv", index=False)

print(pd.crosstab(events.storm_type, events.split, margins=True))
print("dev storms:", sorted(dev))
print("excluded storms:", int((~events.include).sum()))
print("saved reports/event_manifest.csv")
