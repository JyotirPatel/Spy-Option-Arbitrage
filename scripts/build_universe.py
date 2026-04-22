from __future__ import annotations

import argparse

from src.analysis.universe import build_research_universe
from src.data.quality_checks import apply_glasserman_style_filters
from src.utils.io_utils import read_table, write_table


def main() -> None:
    parser = argparse.ArgumentParser(description="Build research-ready options universe.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-volume", type=int, default=1)
    parser.add_argument("--min-abs-delta", type=float, default=0.01)
    parser.add_argument("--max-abs-delta", type=float, default=0.99)
    parser.add_argument("--require-ask-ge-bid", action="store_true")
    args = parser.parse_args()

    df = read_table(args.input)
    universe = build_research_universe(df)
    universe = apply_glasserman_style_filters(
        universe,
        min_volume=args.min_volume,
        min_abs_delta=args.min_abs_delta,
        max_abs_delta=args.max_abs_delta,
        require_ask_ge_bid=args.require_ask_ge_bid,
    )
    write_table(universe, args.output)


if __name__ == "__main__":
    main()