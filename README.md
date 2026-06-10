# World Cup Score Model

A small, transparent Python project for predicting exact scores in a friendly World Cup prediction pool.

This is a toy sports analytics model, not a betting model. It does not scrape betting websites, does not use odds, and should not be used to place bets.

## Model Summary

The model combines two simple channels:

1. A long-term FIFA/Elo-style strength estimate based on FIFA ranking points.
2. A short-term recent-form adjustment based on each team's last five international results.

FIFA ranking points provide the long-term prior. Recent results are converted into attack and defence residuals after correcting for opponent strength using those same FIFA points. Scores are then generated with an independent Poisson model.

The model is deliberately conservative because last-five-match form is noisy.

## Inputs

### `fixtures.csv`

```csv
date,team_a,team_b,neutral
2026-06-11,Mexico,South Africa,False
2026-06-12,England,USA,True
```

Required columns:

- `date`
- `team_a`
- `team_b`
- `neutral`

### `fifa_rankings.csv`

Use FIFA ranking points, not rank number.

```csv
team,fifa_points
Argentina,1889.0
France,1854.0
England,1813.0
```

Required columns:

- `team`
- `fifa_points`

### `recent_results.csv`

```csv
date,team_a,team_b,goals_a,goals_b,neutral
2025-11-18,England,Italy,2,1,True
2025-11-18,France,Germany,1,1,False
```

Required columns:

- `date`
- `team_a`
- `team_b`
- `goals_a`
- `goals_b`
- `neutral`

## How It Works

### FIFA Strength Channel

For a fixture with teams A and B:

```text
rating_diff = fifa_points_a - fifa_points_b
fifa_goal_diff = k_fifa * rating_diff / 100
```

The default `k_fifa` is `0.15`, so a 100 point FIFA advantage gives a `+0.15` expected goal difference.

### Expected Goals

The model starts from a total expected goals value, defaulting to `2.4`:

```text
lambda_a = total_goals / 2 + goal_diff / 2
lambda_b = total_goals / 2 - goal_diff / 2
```

Lambdas are clipped to sensible bounds. Defaults are `0.2` and `4.0`.

For non-neutral fixtures involving a World Cup co-host, the model adds a small expected-goals bonus to the host team's lambda. The default `host_goal_bonus` is `0.15` for `Canada`, `Mexico`, and `USA`.

### Recent Form

For each team, the last five matches are compared with FIFA-only expectations:

```text
attack_residual = actual_goals_for - expected_goals_for
defence_residual = actual_goals_against - expected_goals_against
```

Lower defence residuals are better because the team conceded fewer goals than expected.

Recency weights are applied as:

```text
[1.0, 0.8, 0.6, 0.4, 0.2]
```

The most recent match receives weight `1.0`. Teams with no recent matches get zero attack and defence residuals.

### Combining Channels

For fixture A vs B:

```text
form_goal_diff =
    recent_attack_A
  - recent_defence_B
  - recent_attack_B
  + recent_defence_A

combined_goal_diff = fifa_goal_diff + form_weight * form_goal_diff
```

The default `form_weight` is `0.1`. This deliberately keeps recent form much weaker than the FIFA-points channel.

### Scoreline Probabilities

The model uses independent Poisson distributions:

```text
P(A=i, B=j) = Poisson(i | lambda_a) * Poisson(j | lambda_b)
```

It evaluates scorelines from `0` to `max_goals` for both teams. The default `max_goals` is `6`.

By default, the recommended score uses calibrated selection rather than always taking the single modal scoreline. It considers scorelines whose probability is at least `55%` of the modal scoreline probability, then prefers a total-goals count near the ceiling of `lambda_a + lambda_b`. This keeps the selected predictions closer to the model's expected total goals while still choosing plausible exact scores. Use `--score-selection modal` to return to pure modal score picking.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run Predictions

```bash
python predict_scores.py \
  --fixtures fixtures.csv \
  --rankings fifa_rankings.csv \
  --recent-results recent_results.csv \
  --output predictions.csv
```

Optional parameters:

```bash
python predict_scores.py \
  --fixtures example_data/fixtures.csv \
  --rankings example_data/fifa_rankings.csv \
  --recent-results example_data/recent_results.csv \
  --output predictions.csv \
  --k-fifa 0.15 \
  --total-goals 2.4 \
  --form-weight 0.1 \
  --host-goal-bonus 0.15 \
  --min-lambda 0.2 \
  --max-lambda 4.0 \
  --max-goals 6 \
  --score-selection calibrated \
  --calibration-probability-floor 0.55
```

## Output

The output CSV includes:

- `date`
- `team_a`
- `team_b`
- `lambda_a`
- `lambda_b`
- `predicted_goals_a`
- `predicted_goals_b`
- `recommended_score`
- `top_1_score`, `top_1_probability`
- `top_2_score`, `top_2_probability`
- `top_3_score`, `top_3_probability`
- `fifa_goal_diff_component`
- `form_goal_diff_component`
- `combined_goal_diff`

## Tests

```bash
pytest
```

## Summarize Predictions

After generating `predictions.csv`, summarize the statistical properties of the predicted scorelines:

```bash
python summarize_predictions.py --predictions predictions.csv
```

The summary reports match count, draw count, winner/loser goal means and standard deviations, absolute goal-difference mean and standard deviation, and mean total goals. Draws contribute equal winner and loser goals with a goal difference of zero.
