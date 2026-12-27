SCHEMAS = {
    "segments": ["seg_id", "length_m", "x", "y", "elev", "twi", "dtw"],
    "edges": ["u", "v"],
    "events": ["event_id", "start", "end", "storm_type", "split", "include", "reason"],
    "depth": ["event_id", "time", "seg_id", "depth_m"],
    "forcing": ["event_id", "time", "rain_mm", "tide_m"],
    "trips": ["trip_id", "event_id", "class", "origin", "dest", "t0", "dry_len_m"],
    "forecasts": ["event_id", "t_issue", "lead_h", "seg_id", "depth_pred"],
    "candidates": ["trip_id", "event_id", "cand_id", "j_first", "j_last",
                   "route", "length_m", "crosses"],
}

def check(df, name):
    missing = [c for c in SCHEMAS[name] if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")
    return df
