"""Reusable analytics helpers for NFL Performance Intelligence."""

import numpy as np
import pandas as pd


IDENTIFIER_COLUMNS = {
    "nfl_id", "player_id", "season", "draft_year", "event_id",
    "attempt", "player_name", "display_name", "position_group",
    "nfl_position", "combine_position", "entity_type", "drill_type",
    "drill_name", "time", "date",
}

EXPOSURE_COLUMNS = {
    "player_play_records", "games_played", "games", "snaps",
    "snap_count", "plays", "player_games",
}

NON_PERFORMANCE_PREFIXES = (
    "combine_", "tracking_", "movement_", "ngs_",
)


def _numeric_columns(df):
    """Return numeric columns, including numeric strings where possible."""
    if df is None or df.empty:
        return []

    result = []
    for column in df.columns:
        converted = pd.to_numeric(df[column], errors="coerce")
        if converted.notna().any():
            result.append(column)
    return result


def metric_columns(df, include_combine=False):
    """Return numeric analysis columns after excluding identifiers."""
    columns = []
    for column in _numeric_columns(df):
        lower = column.lower()
        if lower in IDENTIFIER_COLUMNS or lower.endswith("_id"):
            continue
        if not include_combine and lower.startswith(NON_PERFORMANCE_PREFIXES):
            continue
        columns.append(column)
    return columns


def performance_metric_columns(df):
    """Return numeric NFL performance outcomes, excluding exposure fields."""
    columns = []
    for column in _numeric_columns(df):
        lower = column.lower()

        if lower in IDENTIFIER_COLUMNS or lower.endswith("_id"):
            continue
        if lower in EXPOSURE_COLUMNS:
            continue
        if lower.startswith(NON_PERFORMANCE_PREFIXES):
            continue
        if lower in {"draft_round", "draft_pick_within_round", "draft_overall_pick"}:
            continue

        columns.append(column)

    return columns


def combine_metric_columns(df):
    """Return numeric Combine movement and drill features."""
    columns = []
    for column in _numeric_columns(df):
        lower = column.lower()

        if lower in IDENTIFIER_COLUMNS or lower.endswith("_id"):
            continue
        if lower in {"draft_year", "season"}:
            continue

        columns.append(column)

    return columns


def metric_label(column):
    """Convert a snake_case column name into a readable label."""
    replacements = {
        "ngs": "NGS",
        "yac": "YAC",
        "epa": "EPA",
        "td": "TD",
        "id": "ID",
    }

    words = str(column).replace("_", " ").split()
    return " ".join(replacements.get(word.lower(), word.title()) for word in words)


def summarize_metric(df, metric):
    """Return robust descriptive statistics in a two-column DataFrame."""
    if df is None or metric not in df.columns:
        return pd.DataFrame(columns=["Statistic", "Value"])

    values = pd.to_numeric(df[metric], errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan).dropna()

    if values.empty:
        return pd.DataFrame({
            "Statistic": ["Observations"],
            "Value": [0],
        })

    summary = [
        ("Observations", int(values.count())),
        ("Mean", float(values.mean())),
        ("Median", float(values.median())),
        ("Standard deviation", float(values.std(ddof=1)) if len(values) > 1 else np.nan),
        ("Minimum", float(values.min())),
        ("25th percentile", float(values.quantile(0.25))),
        ("75th percentile", float(values.quantile(0.75))),
        ("Maximum", float(values.max())),
    ]

    return pd.DataFrame(summary, columns=["Statistic", "Value"])


def player_metric_summary(df, metric):
    """Aggregate a metric to one row per NFL player ID."""
    if df is None or df.empty or metric not in df.columns or "nfl_id" not in df.columns:
        return pd.DataFrame(columns=["nfl_id", metric, "player_season_records"])

    work = df[["nfl_id", metric]].copy()
    work[metric] = pd.to_numeric(work[metric], errors="coerce")
    work = work.replace([np.inf, -np.inf], np.nan).dropna(subset=[metric])

    if work.empty:
        return pd.DataFrame(columns=["nfl_id", metric, "player_season_records"])

    return (
        work.groupby("nfl_id", as_index=False)
        .agg(
            **{
                metric: (metric, "mean"),
                "player_season_records": (metric, "count"),
            }
        )
    )


def correlation_summary(df, xcol, ycol):
    """Calculate Pearson and Spearman correlations with safe edge handling."""
    if df is None or xcol not in df.columns or ycol not in df.columns:
        return None

    work = df[[xcol, ycol]].copy()
    work[xcol] = pd.to_numeric(work[xcol], errors="coerce")
    work[ycol] = pd.to_numeric(work[ycol], errors="coerce")
    work = work.replace([np.inf, -np.inf], np.nan).dropna()

    if len(work) < 3:
        return None
    if work[xcol].nunique() < 2 or work[ycol].nunique() < 2:
        return None

    return {
        "observations": int(len(work)),
        "pearson_r": float(work[xcol].corr(work[ycol], method="pearson")),
        "spearman_rho": float(work[xcol].corr(work[ycol], method="spearman")),
    }
