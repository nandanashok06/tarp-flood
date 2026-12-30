"""B3: depth 1 and 2 hours ahead.

python src/predict/run.py fake|real               persistence and LightGBM, saves forecasts
python src/predict/run.py fake|real persistence   persistence scores only, saves nothing
"""
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

sys.path.append(str(Path(__file__).resolve().parent))
from features import NAMES, neighbours, storm_features

LEADS = (1, 2)
WET_M = 0.10  # extra score on streets that really have water
ROUNDS = 300  # fixed in advance, not tuned
PARAMS = {"objective": "regression", "learning_rate": 0.05, "num_leaves": 63,
          "min_data_in_leaf": 200, "deterministic": True, "force_row_wise": True,
          "verbosity": -1}


def load_storm(folder, event_id, ids, forcing):
    df = pd.read_parquet(folder / "depth.parquet", columns=["time", "seg_id", "depth_m"],
                         filters=[("event_id", "==", event_id)])
    wide = df.pivot(index="time", columns="seg_id", values="depth_m")
    wide = wide.reindex(columns=ids).sort_index()
    f = forcing[forcing.event_id == event_id].set_index("time").reindex(wide.index)
    d = wide.to_numpy()
    assert not np.isnan(d).any() and f[["rain_mm", "tide_m"]].notna().all().all()
    return wide.index, d, f.rain_mm.to_numpy(), f.tide_m.to_numpy()


def rows(storm, static, adj, lead):
    """Features and target (change in depth) for one storm and one lead."""
    _, d, rain, tide = storm
    X = storm_features(d, rain, tide, static, adj, lead)[:-lead]
    return X.reshape(-1, len(NAMES)), (d[lead:] - d[:-lead]).astype(np.float32).ravel()


def add_scores(total, key, pred, true, limit):
    err, wet, deep = pred - true, true >= WET_M, true >= limit
    new = np.array([err.size, np.abs(err).sum(), (err ** 2).sum(), wet.sum(),
                    (err[wet] ** 2).sum(), deep.sum(), (deep & (pred < limit)).sum(),
                    (~deep).sum(), (~deep & (pred >= limit)).sum()])
    total[key] = total.get(key, 0) + new


def report(total):
    out = []
    for (model, lead), s in sorted(total.items()):
        n, ae, se, nw, sew, nd, miss, ns, false = s
        out.append({"model": model, "lead_h": lead, "mae_m": ae / n, "rmse_m": np.sqrt(se / n),
                    "rmse_wet_m": np.sqrt(sew / max(nw, 1)), "missed_deep": miss / max(nd, 1),
                    "false_deep": false / max(ns, 1)})
    return pd.DataFrame(out)


def fit(storms, ids_train, static, adj, seed):
    import lightgbm as lgb
    parts = [rows(storms[e], static, adj, k) for e in ids_train for k in LEADS]
    X = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    del parts
    data = lgb.Dataset(X, y, feature_name=NAMES, free_raw_data=True)
    return lgb.train(dict(PARAMS, seed=seed), data, num_boost_round=ROUNDS)


def forecast(model, event_id, storm, static, adj, ids):
    """Forecast table for one storm. model=None means persistence."""
    times, d, rain, tide = storm
    tables, preds = [], {}
    for lead in LEADS:
        now = d[:-lead]
        if model is None:
            pred = now
        else:
            X = storm_features(d, rain, tide, static, adj, lead)[:-lead]
            change = model.predict(X.reshape(-1, len(NAMES))).reshape(now.shape)
            pred = np.maximum(now + change, 0)
        preds[lead] = pred
        tables.append(pd.DataFrame({
            "event_id": event_id, "t_issue": np.repeat(times[:-lead], len(ids)),
            "lead_h": lead, "seg_id": np.tile(ids, len(now)), "depth_pred": pred.ravel()}))
    return pd.concat(tables, ignore_index=True), preds


def main(mode, persistence_only):
    folder = Path({"fake": "data/fake", "real": "data/processed"}[mode])
    cfg = yaml.safe_load(open("configs/main.yaml"))
    limit, seed = cfg["flood_threshold_m"], cfg["global_seed"]
    segments = pd.read_parquet(folder / "segments.parquet").sort_values("seg_id")
    edges = pd.read_parquet(folder / "edges.parquet")
    forcing = pd.read_parquet(folder / "forcing.parquet")
    events = pd.read_parquet(folder / "events.parquet")
    events = events[events.include]
    ids = segments.seg_id.to_numpy()
    static = segments[["elev", "twi", "dtw"]].to_numpy(np.float32)
    adj = neighbours(ids, edges.u, edges.v)
    dev = sorted(int(e) for e in events.event_id[events.split == "dev"])
    storms = {e: load_storm(folder, e, ids, forcing) for e in dev}
    print("development storms:", dev, flush=True)

    total = {}
    out_path = folder / "forecasts.parquet"
    real = mode == "real"
    if not persistence_only:
        if real:
            out_path.mkdir(exist_ok=True)  # one file per storm
    written = []
    for event_id in dev:
        started = time.perf_counter()
        storm = storms[event_id]
        d = storm[1]
        for lead in LEADS:
            add_scores(total, ("persistence", lead), d[:-lead], d[lead:], limit)
        if persistence_only:
            continue
        # this storm is left out of its own training data
        model = fit(storms, [e for e in dev if e != event_id], static, adj, seed)
        table, preds = forecast(model, event_id, storm, static, adj, ids)
        for lead in LEADS:
            add_scores(total, ("lightgbm", lead), preds[lead], d[lead:], limit)
        if real:
            table.to_parquet(out_path / f"storm_{event_id:02d}.parquet", index=False)
        else:
            written.append(table)
        print(f"storm {event_id} done in {time.perf_counter() - started:.0f} s", flush=True)

    scores = report(total)
    print("\nDevelopment storms only, each predicted by a model that never saw it")
    print(scores.round(4).to_string(index=False))
    if persistence_only:
        return
    scores.to_csv(folder / "depth_errors.csv", index=False)

    final = fit(storms, dev, static, adj, seed)
    final.save_model(str(folder / "depth_model.txt"))
    if real:
        print("evaluation storms NOT predicted (wait for pre-registration)")
    else:
        for event_id in sorted(set(events.event_id.astype(int)) - set(dev)):
            storm = load_storm(folder, event_id, ids, forcing)
            written.append(forecast(final, event_id, storm, static, adj, ids)[0])
        pd.concat(written, ignore_index=True).to_parquet(out_path, index=False)
    print("saved forecasts to", out_path)


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0] if args else "fake", "persistence" in args[1:])
