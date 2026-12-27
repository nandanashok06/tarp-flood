from pathlib import Path
import pandas as pd
import geopandas as gpd

RAW = Path("data/raw")

print("=== FILES ===")
for p in sorted(RAW.rglob("*")):
    if p.is_file():
        print(p.relative_to(RAW), round(p.stat().st_size / 1e6, 2), "MB")

print("\n=== OTHER TABLES ===")
for name in ["node_data.csv", "tide_data.csv"]:
    t = pd.read_csv(next(RAW.rglob(name)))
    print(name, t.shape)
    print(t.head().to_string())

print("\n=== DEPTH TABLE ===")
w = pd.read_csv(next(RAW.rglob("weather_data.csv")))
print(w.shape)
print(w.dtypes)
print(w.head(10).to_string())
print("Streets with depth:", w["FID_"].nunique())
print("Events:", w["Event"].nunique())

per = w.groupby("Event").agg(
    streets=("FID_", "nunique"),
    hours=("DateTime", "nunique"),
    rows=("FID_", "size"),
    first=("DateTime", "first"),
    last=("DateTime", "last"),
)
per["missing_rows"] = per.streets * per.hours - per.rows
print(per.to_string())

print("\n=== DEPTH VALUES ===")
print(w["w_depth"].describe())
print("Empty values:", w["w_depth"].isna().sum())
print("Negative values:", (w["w_depth"] < 0).sum())
print("Share of rows >= 0.20:", (w["w_depth"] >= 0.20).mean())

print("\n=== SHAPEFILES ===")
ids = set(w["FID_"].unique())
for f in RAW.rglob("*.shp"):
    g = gpd.read_file(f)
    print(f.name, "| shapes:", len(g), "| CRS:", g.crs)
    print(g.drop(columns="geometry").head().to_string())
    for col in g.columns:
        if col.upper().startswith("FID"):
            print("IDs in both files:", len(ids & set(g[col])))

print("\n=== STREET LISTS ===")
for f in RAW.rglob("*.csv"):
    if "Streetshapefile" in str(f):
        s = pd.read_csv(f)
        print(f.name, s.shape, s.columns.tolist())