"""Command-line summary statistics for prediction CSV files."""

from __future__ import annotations

import argparse

import pandas as pd

from score_model.summary import prediction_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize statistical properties of exact-score predictions."
    )
    parser.add_argument("--predictions", required=True, help="Path to predictions CSV.")
    parser.add_argument(
        "--output",
        help="Optional path to write the one-row summary CSV. Prints to stdout by default.",
    )
    parser.add_argument(
        "--decimals",
        type=int,
        default=3,
        help="Decimal places to show when printing to stdout.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predictions = pd.read_csv(args.predictions)
    summary = prediction_summary(predictions)

    if args.output:
        summary.to_csv(args.output, index=False)
    else:
        print(summary.to_string(index=False, float_format=f"{{:.{args.decimals}f}}".format))


if __name__ == "__main__":
    main()
