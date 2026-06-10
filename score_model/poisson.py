"""Poisson scoreline probability helpers."""

from __future__ import annotations

import pandas as pd
from scipy.stats import poisson


def scoreline_probabilities(
    lambda_a: float, lambda_b: float, max_goals: int = 6
) -> pd.DataFrame:
    """Return independent Poisson probabilities for scores from 0 to max_goals."""

    rows = []
    for goals_a in range(max_goals + 1):
        prob_a = poisson.pmf(goals_a, lambda_a)
        for goals_b in range(max_goals + 1):
            probability = prob_a * poisson.pmf(goals_b, lambda_b)
            rows.append(
                {
                    "goals_a": goals_a,
                    "goals_b": goals_b,
                    "score": f"{goals_a}-{goals_b}",
                    "probability": float(probability),
                }
            )
    return pd.DataFrame(rows)


def top_scorelines(
    lambda_a: float, lambda_b: float, max_goals: int = 6, n: int = 3
) -> list[dict[str, object]]:
    """Return the n most likely scorelines as dictionaries."""

    probabilities = scoreline_probabilities(lambda_a, lambda_b, max_goals=max_goals)
    top = probabilities.sort_values(
        ["probability", "goals_a", "goals_b"], ascending=[False, True, True]
    ).head(n)
    return top.to_dict(orient="records")
