from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.io_utils import read_table


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["quote_date"] = pd.to_datetime(out["quote_date"], errors="coerce").dt.normalize()
    out = out.dropna(subset=["quote_date", "option_type", "k1", "k2", "t1", "t2", "severity"])

    out["option_type_num"] = (
        out["option_type"].astype(str).str.strip().str.lower().map({"call": 1.0, "put": 0.0, "c": 1.0, "p": 0.0})
    )

    for c in ["k1", "k2", "t1", "t2", "lhs", "rhs", "severity"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")

    out["severity_ratio"] = out["severity"] / (out[["lhs", "rhs"]].abs().max(axis=1).replace(0, np.nan))
    out["term_gap"] = out["t2"] - out["t1"]
    out["strike_gap"] = out["k2"] - out["k1"]

    pair_cols = ["option_type", "k1", "k2", "t1", "t2"]
    out = out.sort_values(pair_cols + ["quote_date"]).reset_index(drop=True)

    for lag in [1, 2, 3]:
        out[f"severity_lag_{lag}"] = out.groupby(pair_cols)["severity"].shift(lag)

    unique_dates = pd.Series(sorted(out["quote_date"].dropna().unique()))
    next_date_map = {unique_dates.iloc[i]: unique_dates.iloc[i + 1] for i in range(len(unique_dates) - 1)}
    out["next_market_date"] = out["quote_date"].map(next_date_map)
    out["next_same_pair_date"] = out.groupby(pair_cols)["quote_date"].shift(-1)

    # target = 1 if the violation persists into the next trading day, else 0
    out["target"] = (out["next_same_pair_date"] == out["next_market_date"]).astype(int)

    base_date = out["quote_date"].min()
    out["quote_day_index"] = (out["quote_date"] - base_date).dt.days

    keep = [
        "quote_date",
        "quote_day_index",
        "option_type_num",
        "k1",
        "k2",
        "t1",
        "t2",
        "lhs",
        "rhs",
        "severity",
        "severity_ratio",
        "term_gap",
        "strike_gap",
        "severity_lag_1",
        "severity_lag_2",
        "severity_lag_3",
        "target",
    ]
    out = out[keep].copy()

    out = out.replace([np.inf, -np.inf], np.nan)
    for c in out.columns:
        if c not in {"quote_date", "target"}:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    for c in [c for c in out.columns if c not in {"quote_date", "target"}]:
        out[c] = out[c].fillna(out[c].median())
    out["target"] = out["target"].fillna(0).astype(int)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build transformer features from detected violations.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    df = read_table(args.input)
    out = build_features(df)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"Saved {len(out)} rows to {out_path}")
    print("Target distribution:")
    print(out["target"].value_counts(dropna=False))


if __name__ == "__main__":
    main()
