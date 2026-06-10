import pandas as pd
import pytest

from score_model.data import load_rankings
from score_model.model import (
    RecentForm,
    combined_goal_diff,
    compute_team_recent_form,
    fifa_goal_diff,
    get_fifa_points,
    lambdas_from_goal_diff,
)


def test_fifa_goal_diff_sign_and_scale():
    assert fifa_goal_diff(1800, 1700, k_fifa=0.15) == pytest.approx(0.15)
    assert fifa_goal_diff(1700, 1800, k_fifa=0.15) == pytest.approx(-0.15)


def test_lambda_clipping():
    assert lambdas_from_goal_diff(20, total_goals=2.4) == (4.0, 0.2)
    assert lambdas_from_goal_diff(-20, total_goals=2.4) == (0.2, 4.0)


def test_recent_form_residual_calculation_toy_example():
    rankings = pd.DataFrame(
        {
            "team": ["A", "B"],
            "fifa_points": [1800.0, 1700.0],
        }
    )
    results = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-01-01"]),
            "team_a": ["A"],
            "team_b": ["B"],
            "goals_a": [2],
            "goals_b": [0],
            "neutral": [True],
        }
    )

    form = compute_team_recent_form("A", results, rankings)

    # FIFA-only expectation: goal diff 0.15, lambdas 1.275 and 1.125.
    assert form.attack_residual == pytest.approx(2 - 1.275)
    assert form.defence_residual == pytest.approx(0 - 1.125)


def test_missing_recent_form_defaults_to_zero():
    rankings = pd.DataFrame({"team": ["A"], "fifa_points": [1800.0]})
    results = pd.DataFrame(
        columns=["date", "team_a", "team_b", "goals_a", "goals_b", "neutral"]
    )

    form = compute_team_recent_form("A", results, rankings)

    assert form.attack_residual == 0.0
    assert form.defence_residual == 0.0


def test_missing_fifa_ranking_raises_clear_error():
    rankings = pd.DataFrame({"team": ["A"], "fifa_points": [1800.0]})

    with pytest.raises(ValueError, match="Missing FIFA ranking points for team: B"):
        get_fifa_points(rankings, "B")


def test_example_rankings_include_expected_england_points():
    rankings = load_rankings("example_data/fifa_rankings.csv")

    assert get_fifa_points(rankings, "England") == pytest.approx(1827.05)


def test_combined_goal_diff_uses_specified_recent_form_formula():
    form_a = RecentForm(attack_residual=0.5, defence_residual=-0.2)
    form_b = RecentForm(attack_residual=-0.1, defence_residual=0.3)

    form_component, combined = combined_goal_diff(0.2, form_a, form_b, form_weight=0.3)

    assert form_component == pytest.approx(0.5 - 0.3 - (-0.1) + (-0.2))
    assert combined == pytest.approx(0.2 + 0.3 * form_component)
