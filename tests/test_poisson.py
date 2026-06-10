import pytest

from score_model.poisson import scoreline_probabilities, select_scoreline, top_scorelines


def test_poisson_score_probabilities_sum_to_finite_grid_mass():
    probabilities = scoreline_probabilities(1.2, 1.1, max_goals=6)

    assert 0 < probabilities["probability"].sum() <= 1.0


def test_top_scoreline_output_format():
    top = top_scorelines(1.2, 1.1, max_goals=6, n=3)

    assert len(top) == 3
    assert set(top[0]) == {"goals_a", "goals_b", "score", "probability"}
    assert isinstance(top[0]["score"], str)
    assert 0 <= top[0]["probability"] <= 1


def test_calibrated_scoreline_can_upgrade_modal_win_when_reasonably_likely():
    modal = select_scoreline(1.6, 0.9, mode="modal")
    calibrated = select_scoreline(
        1.6, 0.9, mode="calibrated", probability_floor=0.55
    )

    assert modal["score"] == "1-0"
    assert calibrated["score"] == "2-1"


def test_calibrated_scoreline_keeps_modal_draw_for_even_match():
    calibrated = select_scoreline(
        1.2, 1.2, mode="calibrated", probability_floor=0.55
    )

    assert calibrated["score"] == "1-1"


def test_unknown_score_selection_mode_raises_clear_error():
    with pytest.raises(ValueError, match="Unknown score selection mode"):
        select_scoreline(1.2, 1.2, mode="unknown")
