"""CSV loading and validation helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def _load_csv(path: str | Path, required_columns: set[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = required_columns - set(df.columns)
    if missing:
        missing_cols = ", ".join(sorted(missing))
        raise ValueError(f"{path} is missing required columns: {missing_cols}")
    return df


def load_fixtures(path: str | Path) -> pd.DataFrame:
    """Load future fixtures from CSV."""

    df = _load_csv(path, {"date", "team_a", "team_b", "neutral"})
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_rankings(path: str | Path) -> pd.DataFrame:
    """Load FIFA ranking points from CSV."""

    df = _load_csv(path, {"team", "fifa_points"})
    df["fifa_points"] = pd.to_numeric(df["fifa_points"])
    return df


def load_recent_results(path: str | Path) -> pd.DataFrame:
    """Load historical international results from CSV."""

    df = _load_csv(
        path, {"date", "team_a", "team_b", "goals_a", "goals_b", "neutral"}
    )
    df["date"] = pd.to_datetime(df["date"])
    df["goals_a"] = pd.to_numeric(df["goals_a"])
    df["goals_b"] = pd.to_numeric(df["goals_b"])
    return df
