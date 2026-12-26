
import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "integrated_player_performance"
OUTPUT_DIR = BASE_DIR / "position_relationship_screening"
OUTPUT_DIR.mkdir(exist_ok=True)

FILES = {
    "WR_TE": "wr_te_player_season_integrated.csv",
    "DB": "db_player_season_integrated.csv",
    "DL": "dl_player_season_integrated.csv",
    "OL": "ol_player_season_integrated.csv",
}

IDENTIFIERS = {
    "nfl_id",
    "season",
    "draft_year",
    "combine_draft_year",
}

EXPOSURE_TERMS = [
    "snap",
    "game",
    "target_count",
    "non_target",
    "route_records",
    "player_play_records",
    "active",
    "start",
    "opportunit",
    "participation",
    "coverage_assignment",
]

MINIMUM_SAMPLE_SIZE = 12


# ============================================================
# CLASSIFICATION HELPERS
# ============================================================

def classify_column(column):

    name = column.lower()

    if name in IDENTIFIERS:
        return "IDENTIFIER"

    if "status" in name or "match" in name:
        return "DATA_QUALITY"

    if name.startswith("combine_"):

        if "position" in name:
            return "COMBINE_CATEGORICAL"

        if "draft_year" in name:
            return "IDENTIFIER"

        return "COMBINE_PREDICTOR"

    if any(term in name for term in EXPOSURE_TERMS):
        return "EXPOSURE_OR_OPPORTUNITY"

    return "NFL_PERFORMANCE_OR_CONTEXT"


def is_numeric_column(df, column):

    return pd.api.types.is_numeric_dtype(df[column])


# ============================================================
# LOAD AND PROCESS POSITION GROUPS
# ============================================================

catalog_rows = []
correlation_rows = []
season_rows = []

for position, filename in FILES.items():

    print("\n" + "=" * 70)
    print("POSITION:", position)
    print("=" * 70)

    df = pd.read_csv(INPUT_DIR / filename)

    print("Rows:", len(df))
    print("Players:", df["nfl_id"].nunique())

    # --------------------------------------------------------
    # IDENTIFY VARIABLES
    # --------------------------------------------------------

    for column in df.columns:

        catalog_rows.append({
            "position_group": position,
            "column": column,
            "dtype": str(df[column].dtype),
            "classification": classify_column(column),
            "non_missing": df[column].notna().sum(),
            "missing": df[column].isna().sum(),
            "missing_percentage": (
                df[column].isna().mean() * 100
            ),
            "unique_values": df[column].nunique(
                dropna=True
            ),
        })

    predictor_columns = [
        column
        for column in df.columns
        if classify_column(column) == "COMBINE_PREDICTOR"
        and is_numeric_column(df, column)
    ]

    outcome_columns = [
        column
        for column in df.columns
        if classify_column(column)
        == "NFL_PERFORMANCE_OR_CONTEXT"
        and is_numeric_column(df, column)
    ]

    exposure_columns = [
        column
        for column in df.columns
        if classify_column(column)
        == "EXPOSURE_OR_OPPORTUNITY"
        and is_numeric_column(df, column)
    ]

    print("\nCombine predictors:", len(predictor_columns))
    print("Performance/context variables:", len(outcome_columns))
    print("Potential exposure variables:", len(exposure_columns))

    print("\nPredictors:")
    for column in predictor_columns:
        print("-", column)

    print("\nPerformance/context variables:")
    for column in outcome_columns:
        print("-", column)

    print("\nPotential exposure variables:")
    for column in exposure_columns:
        print("-", column)

    # --------------------------------------------------------
    # PLAYER REPEAT AUDIT
    # --------------------------------------------------------

    player_season_counts = (
        df.groupby("nfl_id")["season"]
        .nunique()
    )

    print("\nPlayers appearing in multiple seasons:",
          (player_season_counts > 1).sum())

    # --------------------------------------------------------
    # SEASON-WISE CORRELATION SCREEN
    # --------------------------------------------------------

    print("\nCalculating season-wise Spearman correlations...")

    for season, season_df in df.groupby("season"):

        season_df = season_df.copy()

        season_rows.append({
            "position_group": position,
            "season": season,
            "player_season_rows": len(season_df),
            "unique_players": season_df["nfl_id"].nunique(),
        })

        for predictor in predictor_columns:

            for outcome in outcome_columns:

                pair = season_df[
                    [predictor, outcome]
                ].dropna()

                n = len(pair)

                if n < MINIMUM_SAMPLE_SIZE:
                    continue

                if pair[predictor].nunique() < 2:
                    continue

                if pair[outcome].nunique() < 2:
                    continue

                correlation = pair[
                    predictor
                ].corr(
                    pair[outcome],
                    method="spearman"
                )

                correlation_rows.append({
                    "position_group": position,
                    "season": season,
                    "predictor": predictor,
                    "outcome": outcome,
                    "sample_size": n,
                    "spearman_correlation": correlation,
                    "absolute_correlation": abs(correlation),
                    "predictor_missing_percentage": (
                        season_df[predictor].isna().mean() * 100
                    ),
                    "outcome_missing_percentage": (
                        season_df[outcome].isna().mean() * 100
                    ),
                })


# ============================================================
# CREATE OUTPUT TABLES
# ============================================================

print("\nSaving screening outputs...")

catalog = pd.DataFrame(catalog_rows)

correlations = pd.DataFrame(correlation_rows)

seasons = pd.DataFrame(season_rows)

catalog.to_csv(
    OUTPUT_DIR / "position_variable_catalog.csv",
    index=False
)

correlations.to_csv(
    OUTPUT_DIR / "seasonwise_spearman_screen.csv",
    index=False
)

seasons.to_csv(
    OUTPUT_DIR / "season_sample_sizes.csv",
    index=False
)


# ============================================================
# SUMMARIZE REPEATED ASSOCIATIONS
# ============================================================

if not correlations.empty:

    association_summary = (
        correlations
        .groupby(
            ["position_group", "predictor", "outcome"],
            dropna=False
        )
        .agg(
            seasons_available=("season", "nunique"),
            mean_spearman=("spearman_correlation", "mean"),
            median_spearman=("spearman_correlation", "median"),
            minimum_spearman=("spearman_correlation", "min"),
            maximum_spearman=("spearman_correlation", "max"),
            minimum_sample_size=("sample_size", "min"),
            maximum_sample_size=("sample_size", "max"),
        )
        .reset_index()
    )

    association_summary.to_csv(
        OUTPUT_DIR / "association_consistency_summary.csv",
        index=False
    )

    # Strongest descriptive associations for inspection.
    strongest = association_summary.sort_values(
        "median_spearman",
        key=lambda x: x.abs(),
        ascending=False
    )

    strongest.to_csv(
        OUTPUT_DIR / "strongest_descriptive_associations.csv",
        index=False
    )

else:

    print("WARNING: No eligible correlations were generated.")


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("POSITION-SPECIFIC RELATIONSHIP SCREENING COMPLETE")
print("=" * 70)

print("Variable catalogue rows:", len(catalog))
print("Season-wise correlations:", len(correlations))

if not correlations.empty:

    print(
        "Unique predictor-outcome combinations:",
        correlations.groupby(
            ["position_group", "predictor", "outcome"]
        ).ngroups
    )

    print("\nStrongest descriptive associations:")

    print(
        strongest.head(20)[
            [
                "position_group",
                "predictor",
                "outcome",
                "seasons_available",
                "median_spearman",
                "minimum_sample_size",
            ]
        ].to_string(index=False)
    )

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nNo records removed from source datasets.")
print("No causal or statistical-significance claims made.")
