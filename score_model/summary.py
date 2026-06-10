"""Summary statistics for generated score predictions."""

from __future__ import annotations

import pandas as pd


SUMMARY_COLUMNS = [
    "matches",
    "draws",
    "mean_goals_winner",
    "stddev_goals_winner",
    "mean_goals_loser",
    "stddev_goals_loser",
    "mean_goal_diff",
    "stddev_goal_diff",
    "mean_total_goals",
]


def prediction_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    """Compute aggregate statistics from predicted exact scores.

    Draws do not have a true winner or loser. For summary purposes, winner goals
    are the higher score and loser goals are the lower score, so draws contribute
    the same value to both and a goal difference of zero.
    """

    required = {"predicted_goals_a", "predicted_goals_b"}
    missing = required - set(predictions.columns)
    if missing:
        missing_cols = ", ".join(sorted(missing))
        raise ValueError(f"Predictions are missing required columns: {missing_cols}")

    goals_a = pd.to_numeric(predictions["predicted_goals_a"])
    goals_b = pd.to_numeric(predictions["predicted_goals_b"])
    winner_goals = pd.concat([goals_a, goals_b], axis=1).max(axis=1)
    loser_goals = pd.concat([goals_a, goals_b], axis=1).min(axis=1)
    goal_diff = (goals_a - goals_b).abs()
    total_goals = goals_a + goals_b

    summary = {
        "matches": len(predictions),
        "draws": int((goal_diff == 0).sum()),
        "mean_goals_winner": winner_goals.mean(),
        "stddev_goals_winner": winner_goals.std(ddof=0),
        "mean_goals_loser": loser_goals.mean(),
        "stddev_goals_loser": loser_goals.std(ddof=0),
        "mean_goal_diff": goal_diff.mean(),
        "stddev_goal_diff": goal_diff.std(ddof=0),
        "mean_total_goals": total_goals.mean(),
    }
    return pd.DataFrame([summary], columns=SUMMARY_COLUMNS)
