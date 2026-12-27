"""Raw Norfolk files -> shared formats in data/processed."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd

sys.path.append(str(Path(__file__).resolve().parents[1] / "common"))
from schema import check

RAW = Path("data/raw")
OUT = Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)

N_STREETS = 17428
N_ROWS_AFTER_TRIM = 20_460_472
# Incomplete last hours (see change log, change 2)
BROKEN = [(5, "Sep16_21_22"), (31, "Jun21_05_04")]

def find(pattern):
    return next(RAW.rglob(pattern))

def save(df, name):
    check(df, name).to_parquet(OUT / f"{name}.parquet", index=False)
    print("saved", name, df.shape)

def to_time(s):
    return pd.to_datetime(s.astype(str), format="%b%y_%d_%H")

print("reading depth file (takes a few minutes)...")
w = pd.read_csv(find("weather_data.csv"), dtype={"DateTime": "category"})

for event, hour in BROKEN:
    bad = (w.Event == event) & (w.DateTime == hour)
    print("event", event, "removing", bad.sum(), "rows")
    w = w[~bad]
assert len(w) == N_ROWS_AFTER_TRIM, "wrong number of rows left"
assert not w.duplicated(["Event", "DateTime", "FID_"]).any(), "repeated rows"
per_hour = w.groupby(["Event", "DateTime"], observed=True).size()
assert (per_hour == N_STREETS).all(), "an hour is incomplete"

# parse each different time text once
cats = w.DateTime.cat.categories
w["time"] = to_time(pd.Series(cats)).to_numpy()[w.DateTime.cat.codes]

# ---- segments ----
node = pd.read_csv(find("node_data.csv")).sort_values("FID_")
g = gpd.read_file(find("*.shp")).reset_index(drop=True)
assert g.crs.to_epsg() == 26918, "unexpected map projection"
shapes = g.iloc[node.FID_.to_numpy()]
assert (shapes.FULLNAME.fillna("").to_numpy() == node.FULLNAME.fillna("").to_numpy()).all(), "map rows do not match"
assert set(node.FID_) == set(w.FID_.unique()), "street lists differ"

def long_side(geom):
    pts = np.array(geom.minimum_rotated_rectangle.exterior.coords)
    return np.linalg.norm(np.diff(pts, axis=0), axis=1).max()

centre = shapes.geometry.centroid
segments = pd.DataFrame({
    "seg_id": node.FID_.to_numpy(),    
    "length_m": shapes.geometry.area.to_numpy() / 7.31,  # area ÷ usual width
    "x": centre.x.to_numpy(), "y": centre.y.to_numpy(),
    "elev": node.ELV.to_numpy(), "twi": node.TWI.to_numpy(), "dtw": node.DTW.to_numpy(),
})
print(segments.length_m.describe())
print("empty values:\n", segments.isna().sum())
save(segments, "segments")

# ---- depth ----
depth = pd.DataFrame({"event_id": w.Event.to_numpy(), "time": w.time.to_numpy(),
                      "seg_id": w.FID_.to_numpy(), "depth_m": w.w_depth.to_numpy()})
depth = depth.sort_values(["event_id", "time", "seg_id"])
save(depth, "depth")

# ---- forcing ----
rain = w.groupby(["Event", "time"], as_index=False)["RH"].mean()
rain["rain_mm"] = rain.RH * 25.4
tide = pd.read_csv(find("tide_data.csv"))
tide["time"] = to_time(tide.DateTime)
forcing = rain.merge(tide[["time", "TD_HR"]], on="time", how="left", validate="many_to_one")
forcing = forcing.rename(columns={"Event": "event_id", "TD_HR": "tide_m"})
assert forcing[["rain_mm", "tide_m"]].notna().all().all(), "rain or tide missing"
save(forcing[["event_id", "time", "rain_mm", "tide_m"]], "forcing")

# ---- events ----
ev = forcing.groupby("event_id")["time"].agg(start="min", end="max", hours="nunique").reset_index()
span = (ev.end - ev.start).dt.total_seconds() / 3600 + 1
assert (span == ev.hours).all(), "an event has a missing hour"
order = ev.sort_values("start")
gap = (order.start - order.end.shift()).dt.total_seconds() / 3600
assert not (gap < 12).any(), "two events need merging"
ev["storm_type"] = ""   # filled after the team agrees the rule
ev["split"] = ""
ev["include"] = True
ev["reason"] = np.where(ev.event_id.isin([5, 31]), "kept; incomplete last hour removed", "")
save(ev[["event_id", "start", "end", "storm_type", "split", "include", "reason"]], "events")
