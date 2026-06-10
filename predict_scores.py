"""Command-line entry point for World Cup score predictions."""

from __future__ import annotations

import argparse

from score_model.data import load_fixtures, load_rankings, load_recent_results
from score_model.model import DEFAULT_K_FIFA, predict_all_fixtures
from score_model.poisson import (
    DEFAULT_CALIBRATION_PROBABILITY_FLOOR,
    DEFAULT_SCORE_SELECTION,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict exact scores for fixtures using FIFA points and recent form."
    )
    parser.add_argument("--fixtures", required=True, help="Path to fixtures CSV.")
    parser.add_argument("--rankings", required=True, help="Path to FIFA rankings CSV.")
    parser.add_argument(
        "--recent-results", required=True, help="Path to recent international results CSV."
    )
    parser.add_argument("--output", required=True, help="Path to write predictions CSV.")
    parser.add_argument("--k-fifa", type=float, default=DEFAULT_K_FIFA)
    parser.add_argument("--total-goals", type=float, default=2.4)
    parser.add_argument("--form-weight", type=float, default=0.1)
    parser.add_argument(
        "--host-goal-bonus",
        type=float,
        default=0.15,
        help="Expected-goals bonus for non-neutral Canada, Mexico, or USA fixtures.",
    )
    parser.add_argument("--min-lambda", type=float, default=0.2)
    parser.add_argument("--max-lambda", type=float, default=4.0)
    parser.add_argument("--max-goals", type=int, default=6)
    parser.add_argument(
        "--score-selection",
        choices=["calibrated", "modal"],
        default=DEFAULT_SCORE_SELECTION,
        help="How to choose the recommended exact score from the Poisson grid.",
    )
    parser.add_argument(
        "--calibration-probability-floor",
        type=float,
        default=DEFAULT_CALIBRATION_PROBABILITY_FLOOR,
        help="For calibrated selection, only consider scores at least this fraction of the modal score probability.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    fixtures = load_fixtures(args.fixtures)
    rankings = load_rankings(args.rankings)
    recent_results = load_recent_results(args.recent_results)

    predictions = predict_all_fixtures(
        fixtures=fixtures,
        rankings=rankings,
        recent_results=recent_results,
        k_fifa=args.k_fifa,
        total_goals=args.total_goals,
        form_weight=args.form_weight,
        host_goal_bonus=args.host_goal_bonus,
        min_lambda=args.min_lambda,
        max_lambda=args.max_lambda,
        max_goals=args.max_goals,
        score_selection=args.score_selection,
        calibration_probability_floor=args.calibration_probability_floor,
    )
    predictions.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
