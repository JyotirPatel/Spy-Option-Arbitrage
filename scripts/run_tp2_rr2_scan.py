from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from src.tp2.detection import detect_tp2_violations
from src.rr2.detection import detect_rr2_violations
from src.utils.io_utils import read_table


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TP2 and RR2 violation detection.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--price-col", default="mid")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = read_table(args.input)
    calls = df[df["option_type"] == "call"].copy()
    puts = df[df["option_type"] == "put"].copy()

    tp2 = detect_tp2_violations(calls, price_col=args.price_col)
    rr2 = detect_rr2_violations(puts, price_col=args.price_col)

    tp2.to_parquet(output_dir / "tp2_violations.parquet", index=False)
    rr2.to_parquet(output_dir / "rr2_violations.parquet", index=False)
    pd.concat([tp2, rr2], ignore_index=True).to_parquet(output_dir / "violations.parquet", index=False)

    print(f"TP2 violations: {len(tp2)}")
    print(f"RR2 violations: {len(rr2)}")


if __name__ == "__main__":
    main()
