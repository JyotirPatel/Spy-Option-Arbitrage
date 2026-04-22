from __future__ import annotations

import argparse

from src.data.normalize_daily_wide import normalize_daily_wide_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize malformed wide daily options CSV into long-form table.")
    parser.add_argument("--input", required=True, help="Path to raw wide CSV.")
    parser.add_argument("--output", required=True, help="Output path (.csv or .parquet shards).")
    parser.add_argument("--chunksize", type=int, default=250000)
    args = parser.parse_args()

    normalize_daily_wide_csv(args.input, args.output, chunksize=args.chunksize)


if __name__ == "__main__":
    main()
