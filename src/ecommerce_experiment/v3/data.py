"""Point-in-time features, one anchor per visitor per scoring block."""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
SQL = ROOT / "sql/v3_purchase.sql"
BLOCKS = {
    "train": ("2019-10-08", "2019-10-15"),
    "validation": ("2019-10-16", "2019-10-23"),
    "test": ("2019-10-24", "2019-10-31"),
}


def snapshot(con, start, end):
    d = con.execute(SQL.read_text(), [start, end]).df()
    d[["avg_price", "max_price"]] = d[["avg_price", "max_price"]].fillna(0.0)
    if not d.user_id.is_unique or d.isna().any().any():
        raise ValueError("Non-unique user or unknown field")
    return d


def build(processed):
    frames = {}
    with duckdb.connect() as con:
        con.execute("SET threads=3")
        con.execute("SET memory_limit='2500MB'")
        con.execute("SET preserve_insertion_order=false")
        con.read_parquet(
            str(processed / "events" / "**" / "*.parquet"), hive_partitioning=True
        ).create_view("e")
        n, start, last = con.execute(
            "SELECT COUNT(*),min(event_time),max(event_time) FROM e"
        ).fetchone()
        if (
            n != 5099262
            or start.date().isoformat() != "2019-10-01"
            or last.date().isoformat() != "2019-10-31"
        ):
            raise ValueError("Expected V1 sampled October event history")
        for split, (left, right) in BLOCKS.items():
            frame = snapshot(con, left, right)
            frame = frame[frame.t + pd.Timedelta(days=1) <= last].reset_index(drop=True)
            print(split, len(frame), flush=True)
            frames[split] = frame
    for a, b in [("train", "validation"), ("validation", "test")]:
        if frames[a].t.max() + pd.Timedelta(days=1) >= frames[b].t.min():
            raise ValueError("Outcome overlap")
    return frames


def features(d):
    x = d.drop(columns=["t", "user_id", "target"])
    if not np.isfinite(x.to_numpy()).all() or (x < 0).any().any():
        raise ValueError("Expected finite nonnegative numeric features")
    return np.log1p(x.astype("float64")).round(9)
