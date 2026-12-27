from pathlib import Path
import geopandas as gpd
import pandas as pd

seg = pd.read_parquet("data/processed/segments.parquet")
g = gpd.read_file(next(Path("data/raw").rglob("*.shp"))).reset_index(drop=True)

old = seg.length_m.to_numpy()
new = g.geometry.iloc[seg.seg_id].area.to_numpy() / 7.31  # area ÷ width
diff = new - old

print("total km, old:", old.sum() / 1000, "new:", new.sum() / 1000)
print(pd.Series(diff).describe())
print("differ by more than 5 m:", (abs(diff) > 5).sum())