"""Poisson scoreline probability helpers."""

from __future__ import annotations

import math

import pandas as pd
from scipy.stats import poisson


DEFAULT_SCORE_SELECTION = "calibrated"
DEFAULT_CALIBRATION_PROBABILITY_FLOOR = 0.55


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


def select_scoreline(
    lambda_a: float,
    lambda_b: float,
    max_goals: int = 6,
    mode: str = DEFAULT_SCORE_SELECTION,
    probability_floor: float = DEFAULT_CALIBRATION_PROBABILITY_FLOOR,
) -> dict[str, object]:
    """Select a recommended scoreline from the Poisson probability grid.

    The modal selector returns the single most likely exact score. The calibrated
    selector chooses among reasonably likely scorelines and prefers total goals
    close to the expected total, which avoids systematically under-picking goals.
    """

    probabilities = scoreline_probabilities(lambda_a, lambda_b, max_goals=max_goals)
    probabilities = probabilities.assign(
        total_goals=probabilities["goals_a"] + probabilities["goals_b"]
    )
    sorted_probabilities = probabilities.sort_values(
        ["probability", "goals_a", "goals_b"], ascending=[False, True, True]
    )
    modal = sorted_probabilities.iloc[0]

    if mode == "modal":
        selected = modal
    elif mode == "calibrated":
        if int(modal["goals_a"]) == int(modal["goals_b"]):
            target_total = math.floor(lambda_a + lambda_b)
        else:
            target_total = math.ceil(lambda_a + lambda_b)
        minimum_probability = float(modal["probability"]) * probability_floor
        candidates = probabilities.loc[
            probabilities["probability"] >= minimum_probability
        ].copy()
        candidates["total_distance"] = (candidates["total_goals"] - target_total).abs()
        selected = candidates.sort_values(
            ["total_distance", "probability", "total_goals", "goals_a", "goals_b"],
            ascending=[True, False, False, True, True],
        ).iloc[0]
    else:
        raise ValueError(f"Unknown score selection mode: {mode}")

    return {
        "goals_a": int(selected["goals_a"]),
        "goals_b": int(selected["goals_b"]),
        "score": str(selected["score"]),
        "probability": float(selected["probability"]),
    }
