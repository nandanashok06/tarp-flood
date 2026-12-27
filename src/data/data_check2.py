from pathlib import Path
import pandas as pd
import geopandas as gpd

RAW = Path("data/raw")

def find(pattern):
    return next(RAW.rglob(pattern))

print("=== VARIABLE DESCRIPTIONS ===")
print(find("variable_description.csv").read_text(errors="replace"))

print("\n=== DO STREET IDS MATCH THE MAP? ===")
node = pd.read_csv(find("node_data.csv"))
g = gpd.read_file(find("*.shp"))
print("map columns:", list(g.columns))
names = g["FULLNAME"].fillna("").reset_index(drop=True)
n = len(node)
same = node["FULLNAME"].fillna("").values == names.iloc[node["FID_"]].values
print("FID_ runs 0 to n-1:", (node["FID_"].values == range(n)).all())
print("names match:", same.sum(), "of", n)
if not same.all():
    print("first mismatch at FID_", node["FID_"][~same].iloc[0])

print("\n=== EVENTS 5 AND 31: WHICH HOURS ARE SHORT? ===")
w = pd.read_csv(find("weather_data.csv"), usecols=["FID_", "DateTime", "Event"])
total = w["FID_"].nunique()
for ev in [5, 31]:
    c = w[w.Event == ev].groupby("DateTime", sort=False).size()
    print("event", ev, "short hours:", c[c < total].to_dict())

print("\n=== ORIGINAL FILES FOR 5 AND 31 ===")
for pattern in ["5_*Binata.csv", "31_*Binata.csv"]:
    f = find(pattern)
    o = pd.read_csv(f)
    print(f.name, "rows, columns:", o.shape)
    print(o.head(3).to_string())
    print(o.tail(3).to_string())

print("\n=== TIME GAPS ===")
w["t"] = pd.to_datetime(w["DateTime"], format="%b%y_%d_%H")
per = w.groupby("Event")["t"].agg(["min", "max", "nunique"])
span = (per["max"] - per["min"]).dt.total_seconds() / 3600 + 1
print("events with a missing hour:", per.index[span != per["nunique"]].tolist())
per = per.sort_values("min")
gap = (per["min"] - per["max"].shift()).dt.total_seconds() / 3600
print("events starting under 12 h after the previous one:", per.index[gap < 12].tolist())