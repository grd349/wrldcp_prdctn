from score_model.poisson import scoreline_probabilities, top_scorelines


def test_poisson_score_probabilities_sum_to_finite_grid_mass():
    probabilities = scoreline_probabilities(1.2, 1.1, max_goals=6)

    assert 0 < probabilities["probability"].sum() <= 1.0


def test_top_scoreline_output_format():
    top = top_scorelines(1.2, 1.1, max_goals=6, n=3)

    assert len(top) == 3
    assert set(top[0]) == {"goals_a", "goals_b", "score", "probability"}
    assert isinstance(top[0]["score"], str)
    assert 0 <= top[0]["probability"] <= 1
