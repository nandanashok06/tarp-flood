from pathlib import Path
import pandas as pd

RAW = Path("data/raw")
w = pd.read_csv(next(RAW.rglob("weather_data.csv")))

# Incomplete last hours (see CHANGES.md, change 2)
BROKEN = [(5, "Sep16_21_22"), (31, "Jun21_05_04")]
for event, hour in BROKEN:
    bad = (w.Event == event) & (w.DateTime == hour)
    print("event", event, "removing", bad.sum(), "rows")
    w = w[~bad]

# Safety checks
assert len(w) == 20_460_472, "wrong number of rows left"
assert (w.groupby(["Event", "DateTime"]).size() == 17428).all(), "an hour is still incomplete"
print("OK:", len(w), "rows")