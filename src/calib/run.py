"""Certificate and calibration (Member C). Skeleton: read inputs, print row counts.
python src/calib/run.py fake
python src/calib/run.py real
"""
import sys
from pathlib import Path
import pandas as pd

FOLDERS = {"fake": Path("data/fake"), "real": Path("data/processed")}
INPUTS = ["segments", "edges", "events", "depth", "forcing", "trips", "candidates"]

mode = sys.argv[1] if len(sys.argv) > 1 else "fake"
folder = FOLDERS[mode]

for name in INPUTS:
    path = folder / f"{name}.parquet"
    if path.exists():
        print(name, len(pd.read_parquet(path)), "rows")
    else:
        print(name, "not there yet")