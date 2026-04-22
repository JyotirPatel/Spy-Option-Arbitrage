from __future__ import annotations

import pandas as pd


def build_transformer_feature_table(violations: pd.DataFrame, lookback_days: int = 3) -> pd.DataFrame:
    """Build a compact feature table locally for later Colab training.

    This keeps transformer *training* off the local machine while still allowing
    feature engineering, labeling, and export locally.
    """
    if violations.empty:
        return violations.copy()

    df = violations.copy()
    df["quote_date"] = pd.to_datetime(df["quote_date"], errors="coerce")
    df = df.sort_values(["option_type", "quote_date", "k1", "k2", "t1", "t2"]).reset_index(drop=True)

    # Core numeric features already present in the scan output.
    df["severity_ratio"] = df["severity"] / df[["lhs", "rhs"]].abs().max(axis=1).replace(0, pd.NA)
    df["term_gap"] = df["t2"] - df["t1"]
    df["strike_gap"] = df["k2"] - df["k1"]

    group_cols = ["option_type", "k1", "k2", "t1", "t2"]
    for lag in range(1, lookback_days + 1):
        df[f"severity_lag_{lag}"] = df.groupby(group_cols)["severity"].shift(lag)

    # A simple local target: whether the same pair is absent the next day.
    # This approximates "correction by next observation" and is intentionally
    # lightweight so you can refine it later with richer labels.
    next_date = df.groupby(group_cols)["quote_date"].shift(-1)
    df["days_until_next_obs"] = (next_date - df["quote_date"]).dt.days
    df["target"] = ((df["days_until_next_obs"].isna()) | (df["days_until_next_obs"] > 1)).astype(int)

    feature_order = [
        "quote_date", "option_type", "k1", "k2", "t1", "t2",
        "lhs", "rhs", "severity", "severity_ratio", "term_gap", "strike_gap",
    ] + [f"severity_lag_{lag}" for lag in range(1, lookback_days + 1)] + ["target"]

    existing = [c for c in feature_order if c in df.columns]
    remainder = [c for c in df.columns if c not in existing]
    return df.loc[:, existing + remainder]
