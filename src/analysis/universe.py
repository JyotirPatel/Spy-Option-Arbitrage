from __future__ import annotations

import pandas as pd


REQUIRED_COLUMNS = [
    "quote_date",
    "expiration_date",
    "strike",
    "option_type",
    "mid",
    "bid",
    "ask",
    "delta",
]


def build_research_universe(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for research universe: {missing}")

    out = df.copy()

    out["quote_date"] = pd.to_datetime(out["quote_date"], errors="coerce").dt.normalize()
    out["expiration_date"] = pd.to_datetime(out["expiration_date"], errors="coerce").dt.normalize()
    out["strike"] = pd.to_numeric(out["strike"], errors="coerce")
    out["mid"] = pd.to_numeric(out["mid"], errors="coerce")
    out["bid"] = pd.to_numeric(out["bid"], errors="coerce")
    out["ask"] = pd.to_numeric(out["ask"], errors="coerce")
    out["delta"] = pd.to_numeric(out["delta"], errors="coerce")

    out["option_type"] = (
        out["option_type"]
        .astype(str)
        .str.strip()
        .str.lower()
        .replace({"c": "call", "p": "put"})
    )

    out = out.dropna(subset=["quote_date", "expiration_date", "strike", "option_type", "mid", "bid", "ask", "delta"])

    out["dte"] = (out["expiration_date"] - out["quote_date"]).dt.days

    # Core paper-style shape: daily cross-sections, positive time to expiry
    out = out[out["dte"] > 0]

    # Keep only recognized option types
    out = out[out["option_type"].isin(["call", "put"])]

    return out.sort_values(
        ["quote_date", "option_type", "expiration_date", "strike"]
    ).reset_index(drop=True)