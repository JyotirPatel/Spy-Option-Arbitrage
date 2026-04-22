from __future__ import annotations

import argparse
import pandas as pd

from src.analysis.profile import build_profile, save_profile
from src.data.quality_checks import build_quality_report
from src.utils.io_utils import read_table


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile normalized options dataset.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    df = read_table(args.input)
    profile = build_profile(df)
    save_profile(profile, args.output_dir)

    report = build_quality_report(df)
    print(report)


if __name__ == "__main__":
    main()
