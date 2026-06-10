import pandas as pd
import pytest

from score_model.summary import prediction_summary


def test_prediction_summary_uses_max_min_goals_for_winner_loser_stats():
    predictions = pd.DataFrame(
        {
            "predicted_goals_a": [2, 1, 0],
            "predicted_goals_b": [0, 1, 3],
        }
    )

    summary = prediction_summary(predictions).iloc[0]

    assert summary["matches"] == 3
    assert summary["draws"] == 1
    assert summary["mean_goals_winner"] == pytest.approx(2.0)
    assert summary["mean_goals_loser"] == pytest.approx(1 / 3)
    assert summary["mean_goal_diff"] == pytest.approx(5 / 3)
    assert summary["mean_total_goals"] == pytest.approx(7 / 3)


def test_prediction_summary_requires_goal_columns():
    with pytest.raises(ValueError, match="predicted_goals_a"):
        prediction_summary(pd.DataFrame({"predicted_goals_b": [1]}))
