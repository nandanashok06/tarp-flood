"""Member B: candidate routes for every trip.  python src/routing/run.py fake|real"""
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

sys.path.append(str(Path(__file__).resolve().parent))
from crossing import TOL_M, crosses
from route_features import NAMES, context, route_features, smoother
from router import Router, margin_grid

COLUMNS = ["trip_id", "event_id", "cand_id", "j_first", "j_last", "route", "length_m",
           "crosses"] + NAMES


def table(path, value, event_id, time_col, ids, **extra):
    """One storm as a table: rows are hours, columns are streets."""
    filters = [("event_id", "==", event_id)] + [(k, "==", v) for k, v in extra.items()]
    df = pd.read_parquet(path, columns=[time_col, "seg_id", value], filters=filters)
    wide = df.pivot(index=time_col, columns="seg_id", values=value)
    return wide.reindex(columns=ids).sort_index()


def main(mode):
    folder = Path({"fake": "data/fake", "real": "data/processed"}[mode])
    missing = [n for n in ("trips", "forecasts") if not (folder / f"{n}.parquet").exists()]
    if missing:
        print("waiting for:", ", ".join(missing), "- nothing written")
        return

    cfg = yaml.safe_load(open("configs/main.yaml"))
    margins, limit = margin_grid(cfg), cfg["flood_threshold_m"]
    speed = cfg["speed_kmh"]
    cap_m = cfg["route_cap_minutes"] * 60 * speed / 3.6

    edges = pd.read_parquet(folder / "edges.parquet")
    segments = pd.read_parquet(folder / "segments.parquet")
    used = segments.seg_id.isin(np.union1d(edges.u, edges.v))
    segments = segments[used].sort_values("seg_id")
    router = Router(segments.seg_id, segments.length_m, edges.u, edges.v)
    ids, pos = router.ids, router.pos
    trips = pd.read_parquet(folder / "trips.parquet")
    if mode == "real":  # evaluation storms wait for pre-registration
        events = pd.read_parquet(folder / "events.parquet")
        trips = trips[trips.event_id.isin(events.event_id[events.split == "dev"])]
        print("real run: development storms only,", len(trips), "trips")
    smooth = smoother(segments.x, segments.y)

    rows, flooded_start = [], 0
    for event_id, storm in trips.groupby("event_id"):
        started = time.perf_counter()
        event_id = int(event_id)
        depth = table(folder / "depth.parquet", "depth_m", event_id, "time", ids)
        preds = [table(folder / "forecasts.parquet", "depth_pred", event_id, "t_issue",
                       ids, lead_h=lead) for lead in (1, 2)]
        d = depth.to_numpy()
        p1, p2 = [p.reindex(depth.index).to_numpy() for p in preds]
        cache = {}
        for trip in storm.itertuples():
            t = depth.index.get_loc(trip.t0)
            now = d[t]
            if now[pos[trip.origin]] >= limit - TOL_M:
                flooded_start += 1  # trip stays, no candidates, counts as refused
                continue
            if t not in cache:  # only data known at departure
                cache[t] = context(d, p1, p2, t, smooth)
            risk = cache[t]["risk"]
            found = router.ladder(trip.origin, trip.dest, risk, margins, limit, cap_m)
            for cand_id, (first, last, route) in enumerate(found):
                at = [pos[s] for s in route]
                length = router.length[at]
                # true depth, used only for the label
                label = crosses(d[t:, at], length, speed, limit)
                rows.append((trip.trip_id, event_id, cand_id, first, last, route,
                             length.sum(), label,
                             *route_features(cache[t], at, length.sum(), trip.dry_len_m,
                                             first, limit)))
        print(f"storm {event_id}: {len(storm)} trips, {time.perf_counter() - started:.1f} s",
              flush=True)

    out = pd.DataFrame(rows, columns=COLUMNS)
    out.to_parquet(folder / "candidates.parquet", index=False)
    print("trips", len(trips), "| candidate routes", len(out))
    print("flooded starts", flooded_start,
          "| trips with no route", len(trips) - out.trip_id.nunique())
    print("share of routes crossing:", round(float(out.crosses.mean()), 3))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fake")
