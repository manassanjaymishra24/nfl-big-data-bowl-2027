
import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "integrated_player_performance"

OUTPUT_DIR = BASE_DIR / "refined_relationship_screening"
OUTPUT_DIR.mkdir(exist_ok=True)

FILES = {
    "WR_TE": "wr_te_player_season_integrated.csv",
    "DB": "db_player_season_integrated.csv",
    "DL": "dl_player_season_integrated.csv",
    "OL": "ol_player_season_integrated.csv",
}

MIN_N = 12

# Only explicitly selected metrics are screened.
# Observed-record counts are deliberately excluded.

OUTCOMES = {

    "WR_TE": {
        "recorded_performance_totals": [
            "total_recorded_rec_yards",
            "total_recorded_yac",
        ],
        "conditional_performance_metrics": [
            "mean_rec_yards_per_populated_C_target",
            "mean_yac_per_populated_C_target",
        ],
        "opportunity_or_coverage": [
            "player_play_records",
            "target_count",
            "non_target_count",
            "c_target_count",
            "route_records_populated",
            "rec_yards_record_count",
            "yac_record_count",
            "alignment_records_populated",
        ],
    },

    "DB": {
        "recorded_performance_totals": [
            "sack_sum",
            "full_sack_count",
            "half_sack_count",
            "tackle_sum",
            "tackle_positive_records",
            "tackle_for_loss_true_records",
            "caused_forced_fumble_true_records",
            "recovered_fumble_true_records",
            "quick_pressure_true_records",
            "unblocked_pressure_true_records",
        ],
        "conditional_performance_metrics": [
            "time_to_pressure_mean",
            "time_to_pressure_median",
        ],
        "opportunity_or_coverage": [
            "player_play_records",
            "coverage_assignment_observed_records",
            "coverage_assignment_at_snap_observed_records",
            "sack_observed_records",
            "tackle_observed_records",
            "time_to_pressure_observed_records",
            "blitzing_observed_records",
            "quick_pressure_observed_records",
            "unblocked_pressure_observed_records",
        ],
    },

    "DL": {
        "recorded_performance_totals": [
            "sack_sum",
            "full_sack_count",
            "half_sack_count",
            "tackle_sum",
            "tackle_positive_records",
            "tackle_for_loss_true_records",
            "caused_forced_fumble_true_records",
            "recovered_fumble_true_records",
            "quick_pressure_true_records",
            "unblocked_pressure_true_records",
        ],
        "conditional_performance_metrics": [
            "time_to_pressure_mean",
            "time_to_pressure_median",
        ],
        "opportunity_or_coverage": [
            "player_play_records",
            "sack_observed_records",
            "tackle_observed_records",
            "time_to_pressure_observed_records",
            "blitzing_observed_records",
            "quick_pressure_observed_records",
            "unblocked_pressure_observed_records",
        ],
    },

    "OL": {
        "recorded_performance_totals": [
            "pressure_allowed_true_records",
            "sack_allowed_sum",
            "sack_allowed_full_count",
            "sack_allowed_half_count",
            "extended_sack_allowed_sum",
            "extended_sack_allowed_full_count",
            "extended_sack_allowed_half_count",
        ],
        "conditional_performance_metrics": [
            "pass_rushers_encountered_mean",
            "pass_rushers_encountered_median",
            "peak_pressure_probability_mean",
            "peak_pressure_probability_median",
            "time_to_pressure_allowed_mean",
            "time_to_pressure_allowed_median",
        ],
        "opportunity_or_coverage": [
            "player_play_records",
            "pressure_allowed_observed_records",
            "sack_allowed_observed_records",
            "extended_sack_allowed_observed_records",
            "pass_rushers_encountered_observed_records",
            "peak_pressure_probability_allowed_observed_records",
            "time_to_pressure_allowed_observed_records",
        ],
    },
}


# ============================================================
# HELPERS
# ============================================================

def get_predictors(df):

    excluded = {
        "combine_combine_position",
        "combine_draft_year",
    }

    return [
        column
        for column in df.columns
        if column.startswith("combine_")
        and column not in excluded
        and pd.api.types.is_numeric_dtype(df[column])
    ]


def screen_correlations(
    df,
    predictors,
    outcomes,
    position,
    outcome_category,
):

    rows = []

    for season, season_df in df.groupby("season"):

        for predictor in predictors:

            for outcome in outcomes:

                if predictor not in season_df.columns:
                    continue

                if outcome not in season_df.columns:
                    continue

                pair = season_df[
                    [predictor, outcome]
                ].apply(
                    pd.to_numeric,
                    errors="coerce"
                ).dropna()

                n = len(pair)

                if n < MIN_N:
                    continue

                if pair[predictor].nunique() < 2:
                    continue

                if pair[outcome].nunique() < 2:
                    continue

                rho = pair[predictor].corr(
                    pair[outcome],
                    method="spearman"
                )

                rows.append({
                    "position_group": position,
                    "outcome_category": outcome_category,
                    "season": season,
                    "predictor": predictor,
                    "outcome": outcome,
                    "sample_size": n,
                    "spearman_rho": rho,
                    "absolute_rho": abs(rho),
                    "predictor_unique_values": (
                        pair[predictor].nunique()
                    ),
                    "outcome_unique_values": (
                        pair[outcome].nunique()
                    ),
                })

    return rows


# ============================================================
# MAIN SCREEN
# ============================================================

all_results = []
coverage_rows = []
excluded_rows = []
repeat_rows = []

for position, filename in FILES.items():

    print("\n" + "=" * 70)
    print("POSITION:", position)
    print("=" * 70)

    df = pd.read_csv(INPUT_DIR / filename)

    predictors = get_predictors(df)

    print("Players:", df["nfl_id"].nunique())
    print("Player-seasons:", len(df))
    print("Combine predictors:", len(predictors))

    # --------------------------------------------------------
    # REPEATED PLAYER AUDIT
    # --------------------------------------------------------

    player_seasons = df.groupby("nfl_id")["season"].nunique()

    repeated = int((player_seasons > 1).sum())

    repeat_rows.append({
        "position_group": position,
        "unique_players": df["nfl_id"].nunique(),
        "players_in_multiple_seasons": repeated,
    })

    # --------------------------------------------------------
    # SCREEN EACH OUTCOME CATEGORY SEPARATELY
    # --------------------------------------------------------

    for category in [
        "recorded_performance_totals",
        "conditional_performance_metrics",
    ]:

        outcomes = OUTCOMES[position][category]

        print("\nCategory:", category)

        for outcome in outcomes:

            if outcome not in df.columns:

                excluded_rows.append({
                    "position_group": position,
                    "outcome": outcome,
                    "reason": "COLUMN_NOT_FOUND",
                })

                print("Missing outcome column:", outcome)
                continue

            coverage_rows.append({
                "position_group": position,
                "outcome_category": category,
                "outcome": outcome,
                "total_rows": len(df),
                "non_missing": df[outcome].notna().sum(),
                "missing": df[outcome].isna().sum(),
                "missing_percentage": (
                    df[outcome].isna().mean() * 100
                ),
                "zero_count": (
                    df[outcome] == 0
                ).sum(),
                "unique_values": df[outcome].nunique(),
            })

        results = screen_correlations(
            df=df,
            predictors=predictors,
            outcomes=outcomes,
            position=position,
            outcome_category=category,
        )

        all_results.extend(results)

        print(
            "Eligible season-wise correlations:",
            len(results)
        )

    # --------------------------------------------------------
    # OPPORTUNITY AND COVERAGE: AUDIT ONLY
    # --------------------------------------------------------

    print("\nOpportunity/coverage variables:")

    for outcome in OUTCOMES[position]["opportunity_or_coverage"]:

        if outcome not in df.columns:
            continue

        print(
            f"{outcome}: "
            f"non-missing={df[outcome].notna().sum()}, "
            f"zeros={(df[outcome] == 0).sum()}, "
            f"missing={df[outcome].isna().sum()}"
        )


# ============================================================
# SAVE SEASON-WISE RESULTS
# ============================================================

results_df = pd.DataFrame(all_results)

if not results_df.empty:

    results_df.to_csv(
        OUTPUT_DIR / "refined_seasonwise_correlations.csv",
        index=False
    )

    # --------------------------------------------------------
    # ASSOCIATION CONSISTENCY
    # --------------------------------------------------------

    consistency = (
        results_df
        .groupby(
            [
                "position_group",
                "outcome_category",
                "predictor",
                "outcome",
            ],
            dropna=False
        )
        .agg(
            seasons_available=("season", "nunique"),
            mean_rho=("spearman_rho", "mean"),
            median_rho=("spearman_rho", "median"),
            minimum_rho=("spearman_rho", "min"),
            maximum_rho=("spearman_rho", "max"),
            minimum_n=("sample_size", "min"),
            maximum_n=("sample_size", "max"),
            positive_seasons=(
                "spearman_rho",
                lambda x: (x > 0).sum()
            ),
            negative_seasons=(
                "spearman_rho",
                lambda x: (x < 0).sum()
            ),
        )
        .reset_index()
    )

    consistency["same_direction_all_seasons"] = (
        (consistency["positive_seasons"] == consistency["seasons_available"])
        | (consistency["negative_seasons"] == consistency["seasons_available"])
    )

    consistency.to_csv(
        OUTPUT_DIR / "association_consistency.csv",
        index=False
    )

    # Rank by absolute median correlation for inspection.
    ranked = consistency.sort_values(
        "median_rho",
        key=lambda x: x.abs(),
        ascending=False
    )

    ranked.to_csv(
        OUTPUT_DIR / "ranked_refined_associations.csv",
        index=False
    )

else:

    print("\nNo eligible correlations were generated.")


# ============================================================
# SAVE AUDIT FILES
# ============================================================

pd.DataFrame(coverage_rows).to_csv(
    OUTPUT_DIR / "performance_outcome_coverage.csv",
    index=False
)

pd.DataFrame(repeat_rows).to_csv(
    OUTPUT_DIR / "repeated_player_audit.csv",
    index=False
)

pd.DataFrame(excluded_rows).to_csv(
    OUTPUT_DIR / "excluded_outcomes.csv",
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("REFINED PERFORMANCE SCREEN COMPLETE")
print("=" * 70)

print("Season-wise correlations:", len(results_df))

print("\nRepeated player audit:")
print(pd.DataFrame(repeat_rows).to_string(index=False))

if not results_df.empty:

    print("\nTop descriptive associations:")

    print(
        ranked.head(25)[
            [
                "position_group",
                "outcome_category",
                "predictor",
                "outcome",
                "seasons_available",
                "median_rho",
                "minimum_n",
                "same_direction_all_seasons",
            ]
        ].to_string(index=False)
    )

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nObserved-record counts were excluded from outcome screening.")
print("No significance or causal claims made.")
print("No source data modified.")
