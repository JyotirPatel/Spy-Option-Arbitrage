from __future__ import annotations

import argparse
from pathlib import Path

from src.backtest.strategies import simple_severity_rank_backtest
from src.utils.io_utils import read_table


def main() -> None:
    parser = argparse.ArgumentParser(description="Run simple severity-ranked violation backtest.")
    parser.add_argument("--violations", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--top-n", type=int, default=10)
    args = parser.parse_args()

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    violations = read_table(args.violations)
    trades = simple_severity_rank_backtest(violations, top_n=args.top_n)
    trades.to_parquet(outdir / "ranked_trades.parquet", index=False)
    print(f"Saved {len(trades)} ranked trades to {outdir}")


if __name__ == "__main__":
    main()
