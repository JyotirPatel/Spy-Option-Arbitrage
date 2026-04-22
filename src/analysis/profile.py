from __future__ import annotations

import json
from pathlib import Path
import pandas as pd



def build_profile(df: pd.DataFrame) -> dict:
    out: dict = {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": list(df.columns),
    }

    if "option_type" in df.columns:
        out["option_type_counts"] = df["option_type"].value_counts(dropna=False).to_dict()
    if "quote_date" in df.columns:
        out["quote_date_min"] = str(df["quote_date"].min())
        out["quote_date_max"] = str(df["quote_date"].max())
    if "expiration_date" in df.columns:
        out["expiration_date_min"] = str(df["expiration_date"].min())
        out["expiration_date_max"] = str(df["expiration_date"].max())
    return out



def save_profile(profile: dict, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "dataset_profile.json").open("w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)
