"""Member B: router. Skeleton: reads inputs, prints row counts."""
import sys
from pathlib import Path
import pyarrow.parquet as pq
FOLDERS = {"fake": Path("data/fake"), "real": Path("data/processed")}
NEEDED = ["segments", "edges", "events", "depth", "forcing"]
LATER = ["trips", "forecasts"]  # may not exist yet

mode = sys.argv[1] if len(sys.argv) > 1 else "fake"
for name in NEEDED + LATER:
    path = FOLDERS[mode] / f"{name}.parquet"
    if name in LATER and not path.exists():
        print(name, "not built yet")
        continue
    print(name, pq.read_metadata(path).num_rows)
