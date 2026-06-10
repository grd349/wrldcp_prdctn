"""Core model functions for FIFA strength, recent form, and predictions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from score_model.poisson import (
    DEFAULT_CALIBRATION_PROBABILITY_FLOOR,
    DEFAULT_SCORE_SELECTION,
    select_scoreline,
    top_scorelines,
)


RECENCY_WEIGHTS = np.array([1.0, 0.8, 0.6, 0.4, 0.2])
HOST_TEAMS = frozenset({"Canada", "Mexico", "USA"})
DEFAULT_K_FIFA = 0.4
DEFAULT_FORM_WEIGHT = 0.1
DEFAULT_HOST_GOAL_BONUS = 0.15


@dataclass(frozen=True)
class RecentForm:
    """Weighted attack and defence residuals for a team."""

    attack_residual: float = 0.0
    defence_residual: float = 0.0


def get_fifa_points(rankings: pd.DataFrame, team: str) -> float:
    """Return FIFA points for a team or raise a clear error."""

    matches = rankings.loc[rankings["team"] == team, "fifa_points"]
    if matches.empty:
        raise ValueError(f"Missing FIFA ranking points for team: {team}")
    return float(matches.iloc[0])


def fifa_goal_diff(
    points_a: float, points_b: float, k_fifa: float = DEFAULT_K_FIFA
) -> float:
    """Convert FIFA point difference into expected goal difference for team A."""

    return k_fifa * (points_a - points_b) / 100.0


def lambdas_from_goal_diff(
    goal_diff: float,
    total_goals: float = 2.4,
    min_lambda: float = 0.2,
    max_lambda: float = 4.0,
) -> tuple[float, float]:
    """Convert expected goal difference into clipped Poisson means."""

    lambda_a = total_goals / 2.0 + goal_diff / 2.0
    lambda_b = total_goals / 2.0 - goal_diff / 2.0
    return (
        float(np.clip(lambda_a, min_lambda, max_lambda)),
        float(np.clip(lambda_b, min_lambda, max_lambda)),
    )


def apply_host_goal_bonus(
    lambda_a: float,
    lambda_b: float,
    team_a: str,
    team_b: str,
    neutral: bool = True,
    host_goal_bonus: float = DEFAULT_HOST_GOAL_BONUS,
    min_lambda: float = 0.2,
    max_lambda: float = 4.0,
) -> tuple[float, float]:
    """Add a small expected-goals bonus for non-neutral host-team fixtures."""

    if not neutral:
        if team_a in HOST_TEAMS:
            lambda_a += host_goal_bonus
        if team_b in HOST_TEAMS:
            lambda_b += host_goal_bonus
    return (
        float(np.clip(lambda_a, min_lambda, max_lambda)),
        float(np.clip(lambda_b, min_lambda, max_lambda)),
    )


def expected_goals_for_match(
    team_a: str,
    team_b: str,
    rankings: pd.DataFrame,
    k_fifa: float = DEFAULT_K_FIFA,
    total_goals: float = 2.4,
    min_lambda: float = 0.2,
    max_lambda: float = 4.0,
) -> tuple[float, float, float]:
    """Return FIFA-only expected goals and goal difference for team A vs team B."""

    points_a = get_fifa_points(rankings, team_a)
    points_b = get_fifa_points(rankings, team_b)
    goal_diff = fifa_goal_diff(points_a, points_b, k_fifa=k_fifa)
    lambda_a, lambda_b = lambdas_from_goal_diff(
        goal_diff,
        total_goals=total_goals,
        min_lambda=min_lambda,
        max_lambda=max_lambda,
    )
    return lambda_a, lambda_b, goal_diff


def _team_match_residual(
    row: pd.Series,
    team: str,
    rankings: pd.DataFrame,
    k_fifa: float,
    total_goals: float,
    min_lambda: float,
    max_lambda: float,
) -> tuple[float, float]:
    """Compute attack and defence residuals for one team in one historical match."""

    lambda_a, lambda_b, _ = expected_goals_for_match(
        row["team_a"],
        row["team_b"],
        rankings,
        k_fifa=k_fifa,
        total_goals=total_goals,
        min_lambda=min_lambda,
        max_lambda=max_lambda,
    )

    if team == row["team_a"]:
        goals_for = row["goals_a"]
        goals_against = row["goals_b"]
        expected_for = lambda_a
        expected_against = lambda_b
    else:
        goals_for = row["goals_b"]
        goals_against = row["goals_a"]
        expected_for = lambda_b
        expected_against = lambda_a

    attack_residual = float(goals_for - expected_for)
    defence_residual = float(goals_against - expected_against)
    return attack_residual, defence_residual


def compute_team_recent_form(
    team: str,
    recent_results: pd.DataFrame,
    rankings: pd.DataFrame,
    k_fifa: float = DEFAULT_K_FIFA,
    total_goals: float = 2.4,
    min_lambda: float = 0.2,
    max_lambda: float = 4.0,
) -> RecentForm:
    """Compute weighted recent-form residuals from a team's last five matches."""

    matches = recent_results[
        (recent_results["team_a"] == team) | (recent_results["team_b"] == team)
    ].sort_values("date", ascending=False)

    if matches.empty:
        return RecentForm()

    matches = matches.head(5)
    attacks: list[float] = []
    defences: list[float] = []

    for _, row in matches.iterrows():
        attack, defence = _team_match_residual(
            row,
            team,
            rankings,
            k_fifa=k_fifa,
            total_goals=total_goals,
            min_lambda=min_lambda,
            max_lambda=max_lambda,
        )
        attacks.append(attack)
        defences.append(defence)

    weights = RECENCY_WEIGHTS[: len(attacks)]
    return RecentForm(
        attack_residual=float(np.average(attacks, weights=weights)),
        defence_residual=float(np.average(defences, weights=weights)),
    )


def compute_all_recent_forms(
    teams: list[str] | set[str],
    recent_results: pd.DataFrame,
    rankings: pd.DataFrame,
    k_fifa: float = DEFAULT_K_FIFA,
    total_goals: float = 2.4,
    min_lambda: float = 0.2,
    max_lambda: float = 4.0,
) -> dict[str, RecentForm]:
    """Compute recent-form residuals for all requested teams."""

    return {
        team: compute_team_recent_form(
            team,
            recent_results,
            rankings,
            k_fifa=k_fifa,
            total_goals=total_goals,
            min_lambda=min_lambda,
            max_lambda=max_lambda,
        )
        for team in sorted(teams)
    }


def combined_goal_diff(
    fifa_goal_diff_component: float,
    form_a: RecentForm,
    form_b: RecentForm,
    form_weight: float = DEFAULT_FORM_WEIGHT,
) -> tuple[float, float]:
    """Combine FIFA goal difference and recent-form residuals."""

    form_goal_diff_component = (
        form_a.attack_residual
        - form_b.defence_residual
        - form_b.attack_residual
        + form_a.defence_residual
    )
    combined = fifa_goal_diff_component + form_weight * form_goal_diff_component
    return float(form_goal_diff_component), float(combined)


def _is_neutral(value: object) -> bool:
    """Normalize CSV boolean-ish values for fixture neutral flags."""

    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y"}
    return bool(value)


def predict_fixture(
    fixture: pd.Series | dict,
    rankings: pd.DataFrame,
    recent_forms: dict[str, RecentForm],
    k_fifa: float = DEFAULT_K_FIFA,
    total_goals: float = 2.4,
    form_weight: float = DEFAULT_FORM_WEIGHT,
    host_goal_bonus: float = DEFAULT_HOST_GOAL_BONUS,
    min_lambda: float = 0.2,
    max_lambda: float = 4.0,
    max_goals: int = 6,
    score_selection: str = DEFAULT_SCORE_SELECTION,
    calibration_probability_floor: float = DEFAULT_CALIBRATION_PROBABILITY_FLOOR,
) -> dict[str, object]:
    """Predict one fixture and return a flat row suitable for CSV output."""

    team_a = fixture["team_a"]
    team_b = fixture["team_b"]
    _, _, fifa_component = expected_goals_for_match(
        team_a,
        team_b,
        rankings,
        k_fifa=k_fifa,
        total_goals=total_goals,
        min_lambda=min_lambda,
        max_lambda=max_lambda,
    )
    form_component, combined_component = combined_goal_diff(
        fifa_component,
        recent_forms.get(team_a, RecentForm()),
        recent_forms.get(team_b, RecentForm()),
        form_weight=form_weight,
    )
    lambda_a, lambda_b = lambdas_from_goal_diff(
        combined_component,
        total_goals=total_goals,
        min_lambda=min_lambda,
        max_lambda=max_lambda,
    )
    lambda_a, lambda_b = apply_host_goal_bonus(
        lambda_a,
        lambda_b,
        team_a,
        team_b,
        neutral=_is_neutral(fixture.get("neutral", True)),
        host_goal_bonus=host_goal_bonus,
        min_lambda=min_lambda,
        max_lambda=max_lambda,
    )
    top_three = top_scorelines(lambda_a, lambda_b, max_goals=max_goals, n=3)
    best = select_scoreline(
        lambda_a,
        lambda_b,
        max_goals=max_goals,
        mode=score_selection,
        probability_floor=calibration_probability_floor,
    )

    output: dict[str, object] = {
        "date": fixture["date"],
        "team_a": team_a,
        "team_b": team_b,
        "lambda_a": lambda_a,
        "lambda_b": lambda_b,
        "predicted_goals_a": best["goals_a"],
        "predicted_goals_b": best["goals_b"],
        "recommended_score": best["score"],
    }

    for idx, scoreline in enumerate(top_three, start=1):
        output[f"top_{idx}_score"] = scoreline["score"]
        output[f"top_{idx}_probability"] = scoreline["probability"]

    output["fifa_goal_diff_component"] = fifa_component
    output["form_goal_diff_component"] = form_component
    output["combined_goal_diff"] = combined_component

    return output


def predict_all_fixtures(
    fixtures: pd.DataFrame,
    rankings: pd.DataFrame,
    recent_results: pd.DataFrame,
    k_fifa: float = DEFAULT_K_FIFA,
    total_goals: float = 2.4,
    form_weight: float = DEFAULT_FORM_WEIGHT,
    host_goal_bonus: float = DEFAULT_HOST_GOAL_BONUS,
    min_lambda: float = 0.2,
    max_lambda: float = 4.0,
    max_goals: int = 6,
    score_selection: str = DEFAULT_SCORE_SELECTION,
    calibration_probability_floor: float = DEFAULT_CALIBRATION_PROBABILITY_FLOOR,
) -> pd.DataFrame:
    """Predict all fixtures and return a DataFrame ready to write to CSV."""

    teams = set(fixtures["team_a"]).union(set(fixtures["team_b"]))
    recent_forms = compute_all_recent_forms(
        teams,
        recent_results,
        rankings,
        k_fifa=k_fifa,
        total_goals=total_goals,
        min_lambda=min_lambda,
        max_lambda=max_lambda,
    )
    rows = [
        predict_fixture(
            fixture,
            rankings,
            recent_forms,
            k_fifa=k_fifa,
            total_goals=total_goals,
            form_weight=form_weight,
            host_goal_bonus=host_goal_bonus,
            min_lambda=min_lambda,
            max_lambda=max_lambda,
            max_goals=max_goals,
            score_selection=score_selection,
            calibration_probability_floor=calibration_probability_floor,
        )
        for _, fixture in fixtures.iterrows()
    ]
    return pd.DataFrame(rows)
