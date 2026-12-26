
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

BASE = Path(__file__).resolve().parent
INPUT = BASE / "integrated_player_performance"
OUTPUT = BASE / "exposure_adjusted_screening"
OUTPUT.mkdir(exist_ok=True)

FILES = {
    "WR_TE": "wr_te_player_season_integrated.csv",
    "DB": "db_player_season_integrated.csv",
    "DL": "dl_player_season_integrated.csv",
    "OL": "ol_player_season_integrated.csv",
}

# Outcome totals and their matching observed-record denominators.
# None means only the broad player-play-record denominator is used.
OUTCOMES = {
    "WR_TE": {
        "total_recorded_rec_yards": "rec_yards_record_count",
        "total_recorded_yac": "yac_record_count",
    },
    "DB": {
        "quick_pressure_true_records": "quick_pressure_observed_records",
        "unblocked_pressure_true_records": "unblocked_pressure_observed_records",
        "sack_sum": "sack_observed_records",
        "full_sack_count": "sack_observed_records",
        "half_sack_count": "sack_observed_records",
        "tackle_sum": "tackle_observed_records",
        "tackle_positive_records": "tackle_observed_records",
        "tackle_for_loss_true_records": None,
        "caused_forced_fumble_true_records": None,
        "recovered_fumble_true_records": None,
    },
    "DL": {
        "quick_pressure_true_records": "quick_pressure_observed_records",
        "unblocked_pressure_true_records": "unblocked_pressure_observed_records",
        "sack_sum": "sack_observed_records",
        "full_sack_count": "sack_observed_records",
        "half_sack_count": "sack_observed_records",
        "tackle_sum": "tackle_observed_records",
        "tackle_positive_records": "tackle_observed_records",
        "tackle_for_loss_true_records": None,
        "caused_forced_fumble_true_records": None,
        "recovered_forced_fumble_true_records": None,
    },
    "OL": {
        "pressure_allowed_true_records": "pressure_allowed_observed_records",
        "sack_allowed_sum": "sack_allowed_observed_records",
        "sack_allowed_full_count": "sack_allowed_observed_records",
        "sack_allowed_half_count": "sack_allowed_observed_records",
        "extended_sack_allowed_sum": "extended_sack_allowed_observed_records",
        "extended_sack_allowed_full_count": "extended_sack_allowed_observed_records",
        "extended_sack_allowed_half_count": "extended_sack_allowed_observed_records",
    },
}

MIN_N = 12


def safe_spearman(x, y):
    valid = pd.DataFrame({"x": x, "y": y}).replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    if len(valid) < MIN_N:
        return None

    if valid["x"].nunique() < 2 or valid["y"].nunique() < 2:
        return None

    rho = spearmanr(valid["x"], valid["y"]).statistic

    if not np.isfinite(rho):
        return None

    return {
        "rho": float(rho),
        "n": len(valid),
    }


def load_position(position, filename):
    df = pd.read_csv(INPUT / filename)

    required = {
        "nfl_id",
        "season",
        "player_play_records",
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"{position}: missing required columns: {sorted(missing)}"
        )

    df["nfl_id"] = df["nfl_id"].astype(str)

    return df


def create_rates(df, position):
    df = df.copy()

    # Broad exposure denominator.
    exposure = pd.to_numeric(
        df["player_play_records"], errors="coerce"
    )

    for outcome, observed_denominator in OUTCOMES[position].items():
        if outcome not in df.columns:
            print(f"WARNING: {position}: missing outcome {outcome}")
            continue

        numerator = pd.to_numeric(
            df[outcome], errors="coerce"
        )

        # Rate per 100 player-play records.
        broad_rate = f"{outcome}_per_100_player_play_records"

        df[broad_rate] = np.where(
            exposure > 0,
            numerator / exposure * 100,
            np.nan,
        )

        # Rate among records where the matching outcome field
        # was observed. This is a conditional recorded-data rate.
        if observed_denominator is not None:
            if observed_denominator not in df.columns:
                print(
                    f"WARNING: {position}: missing denominator "
                    f"{observed_denominator} for {outcome}"
                )
                continue

            denominator = pd.to_numeric(
                df[observed_denominator], errors="coerce"
            )

            observed_rate = f"{outcome}_per_100_observed_records"

            df[observed_rate] = np.where(
                denominator > 0,
                numerator / denominator * 100,
                np.nan,
            )

    return df


def aggregate_player_rates(df, position):
    """Pool numerators and denominators across seasons per player."""

    records = []

    for nfl_id, group in df.groupby("nfl_id"):
        record = {
            "nfl_id": nfl_id,
            "seasons_observed": group["season"].nunique(),
        }

        # Combine predictors should be constant for each player.
        for col in df.columns:
            if col.startswith("combine_") and pd.api.types.is_numeric_dtype(df[col]):
                values = group[col].dropna().unique()
                if len(values) > 1:
                    raise ValueError(
                        f"{position}: {col} changes across seasons "
                        f"for player {nfl_id}"
                    )
                record[col] = values[0] if len(values) else np.nan

        total_exposure = pd.to_numeric(
            group["player_play_records"], errors="coerce"
        ).sum(min_count=1)

        record["total_player_play_records"] = total_exposure

        for outcome, observed_denominator in OUTCOMES[position].items():
            if outcome not in group.columns:
                continue

            numerator = pd.to_numeric(
                group[outcome], errors="coerce"
            ).sum(min_count=1)

            record[f"pooled_{outcome}"] = numerator

            # Pooled rate per 100 player-play records.
            if pd.notna(total_exposure) and total_exposure > 0:
                record[
                    f"{outcome}_per_100_player_play_records"
                ] = numerator / total_exposure * 100
            else:
                record[
                    f"{outcome}_per_100_player_play_records"
                ] = np.nan

            # Pooled rate using matching observed records.
            if (
                observed_denominator is not None
                and observed_denominator in group.columns
            ):
                denominator = pd.to_numeric(
                    group[observed_denominator], errors="coerce"
                ).sum(min_count=1)

                record[
                    f"{outcome}_observed_denominator_total"
                ] = denominator

                if pd.notna(denominator) and denominator > 0:
                    record[
                        f"{outcome}_per_100_observed_records"
                    ] = numerator / denominator * 100
                else:
                    record[
                        f"{outcome}_per_100_observed_records"
                    ] = np.nan

        records.append(record)

    return pd.DataFrame(records)


def run_screen(df, position, level):
    predictors = [
        c for c in df.columns
        if c.startswith("combine_")
        and pd.api.types.is_numeric_dtype(df[c])
    ]

    rate_columns = [
        c for c in df.columns
        if c.endswith("_per_100_player_play_records")
        or c.endswith("_per_100_observed_records")
    ]

    results = []

    for predictor in predictors:
        for outcome in rate_columns:
            result = safe_spearman(df[predictor], df[outcome])

            if result is None:
                continue

            results.append({
                "position_group": position,
                "analysis_level": level,
                "predictor": predictor,
                "outcome_rate": outcome,
                "rho": result["rho"],
                "sample_size": result["n"],
            })

    return results


def main():
    all_season_rates = []
    all_player_rates = []
    all_correlations = []

    print("\nEXPOSURE-ADJUSTED PERFORMANCE SCREEN")
    print("=" * 70)

    for position, filename in FILES.items():
        print(f"\nPOSITION: {position}")
        print("-" * 70)

        df = load_position(position, filename)
        df = create_rates(df, position)

        player_rates = aggregate_player_rates(df, position)

        print(f"Player-seasons: {len(df)}")
        print(f"Unique players: {df['nfl_id'].nunique()}")
        print(f"Player-level pooled rows: {len(player_rates)}")

        season_results = []

        for season, season_df in df.groupby("season"):
            result = run_screen(
                season_df,
                position,
                f"season_{season}",
            )
            season_results.extend(result)

        player_results = run_screen(
            player_rates,
            position,
            "pooled_player_level",
        )

        print(f"Season-wise rate correlations: {len(season_results)}")
        print(f"Pooled player-level correlations: {len(player_results)}")

        all_season_rates.append(
            df.assign(position_group=position)
        )
        all_player_rates.append(
            player_rates.assign(position_group=position)
        )
        all_correlations.extend(season_results)
        all_correlations.extend(player_results)

    season_rates = pd.concat(
        all_season_rates, ignore_index=True
    )
    player_rates = pd.concat(
        all_player_rates, ignore_index=True
    )
    correlations = pd.DataFrame(all_correlations)

    season_rates.to_csv(
        OUTPUT / "season_level_exposure_adjusted_rates.csv",
        index=False,
    )

    player_rates.to_csv(
        OUTPUT / "pooled_player_exposure_adjusted_rates.csv",
        index=False,
    )

    correlations.to_csv(
        OUTPUT / "exposure_adjusted_correlations.csv",
        index=False,
    )

    if not correlations.empty:
        pooled = correlations[
            correlations["analysis_level"] == "pooled_player_level"
        ].copy()

        pooled["absolute_rho"] = pooled["rho"].abs()

        pooled = pooled.sort_values(
            "absolute_rho",
            ascending=False,
        )

        pooled.to_csv(
            OUTPUT / "ranked_pooled_player_correlations.csv",
            index=False,
        )

        print("\nTOP POOLED PLAYER-LEVEL ASSOCIATIONS")
        print("=" * 70)

        print(
            pooled[
                [
                    "position_group",
                    "predictor",
                    "outcome_rate",
                    "rho",
                    "sample_size",
                ]
            ].head(25).to_string(index=False)
        )

    print("\nOUTPUT DIRECTORY:")
    print(OUTPUT.resolve())

    print("\nINTERPRETATION RULES:")
    print("- Rates are per recorded player-play records, not per snaps.")
    print("- Observed-record rates are conditional on field population.")
    print("- Pooled player-level rows avoid repeating players across seasons.")
    print("- These rates do not establish causal effects or true efficiency.")
    print("- OL pressure/sack-allowed rates are adverse outcomes.")
    print("- WR/TE receiving metrics retain their recorded-data limitations.")
    print("- No raw data modified; no outliers removed.")


if __name__ == "__main__":
    main()
