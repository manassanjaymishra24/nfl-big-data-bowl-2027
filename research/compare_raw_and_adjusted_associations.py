
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

BASE = Path(__file__).resolve().parent
INPUT = BASE / "integrated_player_performance"
OUTPUT = BASE / "raw_vs_adjusted_comparison"
OUTPUT.mkdir(exist_ok=True)

FILES = {
    "WR_TE": "wr_te_player_season_integrated.csv",
    "DB": "db_player_season_integrated.csv",
    "DL": "dl_player_season_integrated.csv",
    "OL": "ol_player_season_integrated.csv",
}

# Outcome: matching field-observation denominator.
# None means no specific observed-record denominator is available.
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
        "recovered_fumble_true_records": None,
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


def numeric(series):
    return pd.to_numeric(series, errors="coerce")


def correlation(x, y):
    pair = pd.DataFrame({
        "x": numeric(x),
        "y": numeric(y),
    }).replace([np.inf, -np.inf], np.nan).dropna()

    if len(pair) < MIN_N:
        return np.nan, len(pair)

    if pair["x"].nunique() < 2 or pair["y"].nunique() < 2:
        return np.nan, len(pair)

    rho = spearmanr(pair["x"], pair["y"]).statistic

    if not np.isfinite(rho):
        return np.nan, len(pair)

    return float(rho), len(pair)


def pool_player_data(df, position):
    records = []

    for nfl_id, group in df.groupby("nfl_id"):
        row = {
            "nfl_id": nfl_id,
            "seasons_observed": group["season"].nunique(),
        }

        # Retain one consistent combine value per player.
        predictors = [
            col for col in df.columns
            if col.startswith("combine_")
            and pd.api.types.is_numeric_dtype(df[col])
        ]

        for col in predictors:
            values = numeric(group[col]).dropna().unique()

            if len(values) > 1:
                raise ValueError(
                    f"{position}: inconsistent {col} for {nfl_id}"
                )

            row[col] = values[0] if len(values) else np.nan

        exposure = numeric(
            group["player_play_records"]
        ).sum(min_count=1)

        row["total_player_play_records"] = exposure

        for outcome, denominator_col in OUTCOMES[position].items():
            if outcome not in group.columns:
                continue

            numerator = numeric(
                group[outcome]
            ).sum(min_count=1)

            row[f"raw_{outcome}"] = numerator

            if pd.notna(exposure) and exposure > 0:
                row[f"broad_rate_{outcome}"] = (
                    numerator / exposure * 100
                )
            else:
                row[f"broad_rate_{outcome}"] = np.nan

            if (
                denominator_col is not None
                and denominator_col in group.columns
            ):
                denominator = numeric(
                    group[denominator_col]
                ).sum(min_count=1)

                row[f"observed_denominator_{outcome}"] = denominator

                if pd.notna(denominator) and denominator > 0:
                    row[f"observed_rate_{outcome}"] = (
                        numerator / denominator * 100
                    )
                else:
                    row[f"observed_rate_{outcome}"] = np.nan

        records.append(row)

    return pd.DataFrame(records)


def compare_position(position, filename):
    path = INPUT / filename

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)
    df["nfl_id"] = df["nfl_id"].astype(str)

    pooled = pool_player_data(df, position)

    predictors = [
        col for col in pooled.columns
        if col.startswith("combine_")
        and pd.api.types.is_numeric_dtype(pooled[col])
    ]

    results = []

    for outcome in OUTCOMES[position]:
        raw_col = f"raw_{outcome}"
        broad_col = f"broad_rate_{outcome}"
        observed_col = f"observed_rate_{outcome}"

        if raw_col not in pooled.columns:
            print(f"WARNING: {position}: missing {raw_col}")
            continue

        for predictor in predictors:
            raw_rho, raw_n = correlation(
                pooled[predictor], pooled[raw_col]
            )

            broad_rho, broad_n = correlation(
                pooled[predictor], pooled[broad_col]
            )

            observed_rho = np.nan
            observed_n = 0

            if observed_col in pooled.columns:
                observed_rho, observed_n = correlation(
                    pooled[predictor], pooled[observed_col]
                )

            results.append({
                "position_group": position,
                "predictor": predictor,
                "outcome": outcome,
                "raw_total_rho": raw_rho,
                "raw_n": raw_n,
                "per_100_player_play_rho": broad_rho,
                "broad_rate_n": broad_n,
                "per_100_observed_rho": observed_rho,
                "observed_rate_n": observed_n,
                "raw_to_broad_rho_change": (
                    broad_rho - raw_rho
                    if pd.notna(raw_rho) and pd.notna(broad_rho)
                    else np.nan
                ),
                "raw_to_observed_rho_change": (
                    observed_rho - raw_rho
                    if pd.notna(raw_rho) and pd.notna(observed_rho)
                    else np.nan
                ),
                "broad_sign_preserved": (
                    np.sign(raw_rho) == np.sign(broad_rho)
                    if pd.notna(raw_rho) and pd.notna(broad_rho)
                    else np.nan
                ),
                "observed_sign_preserved": (
                    np.sign(raw_rho) == np.sign(observed_rho)
                    if pd.notna(raw_rho) and pd.notna(observed_rho)
                    else np.nan
                ),
            })

    return pooled, results


def main():
    all_pooled = []
    all_results = []

    print("\nRAW VS EXPOSURE-ADJUSTED ASSOCIATIONS")
    print("=" * 75)

    for position, filename in FILES.items():
        pooled, results = compare_position(position, filename)

        all_pooled.append(
            pooled.assign(position_group=position)
        )
        all_results.extend(results)

        print(f"\n{position}")
        print("-" * 50)
        print(f"Pooled players: {len(pooled)}")
        print(f"Comparisons generated: {len(results)}")

    pooled_all = pd.concat(all_pooled, ignore_index=True)
    comparison = pd.DataFrame(all_results)

    pooled_all.to_csv(
        OUTPUT / "pooled_player_outcomes.csv",
        index=False,
    )

    comparison.to_csv(
        OUTPUT / "raw_vs_adjusted_correlations.csv",
        index=False,
    )

    # Rank relationships by their exposure-adjusted magnitude.
    ranked = comparison.dropna(
        subset=["per_100_player_play_rho"]
    ).copy()

    ranked["absolute_adjusted_rho"] = (
        ranked["per_100_player_play_rho"].abs()
    )

    ranked = ranked.sort_values(
        "absolute_adjusted_rho",
        ascending=False,
    )

    ranked.to_csv(
        OUTPUT / "ranked_adjusted_relationships.csv",
        index=False,
    )

    # Show the strongest adjusted relationships and how they changed.
    print("\nTOP 25 ADJUSTED RELATIONSHIPS")
    print("=" * 75)

    columns = [
        "position_group",
        "predictor",
        "outcome",
        "raw_total_rho",
        "per_100_player_play_rho",
        "per_100_observed_rho",
        "raw_to_broad_rho_change",
        "broad_sign_preserved",
        "broad_rate_n",
    ]

    print(
        ranked[columns].head(25).round(3).to_string(index=False)
    )

    # Summary: how often does the direction survive adjustment?
    summary = (
        comparison.groupby("position_group")
        .agg(
            comparisons=("outcome", "size"),
            broad_sign_preserved=("broad_sign_preserved", "sum"),
            broad_sign_changed=("broad_sign_preserved",
                                lambda x: (x == False).sum()),
            mean_absolute_raw_to_broad_change=(
                "raw_to_broad_rho_change",
                lambda x: x.abs().mean(),
            ),
        )
        .reset_index()
    )

    summary.to_csv(
        OUTPUT / "adjustment_effect_summary.csv",
        index=False,
    )

    print("\nADJUSTMENT EFFECT SUMMARY")
    print("=" * 75)
    print(summary.round(3).to_string(index=False))

    print("\nOUTPUT DIRECTORY:")
    print(OUTPUT.resolve())

    print("\nIMPORTANT:")
    print("- All comparisons use pooled one-row-per-player data.")
    print("- Raw and adjusted correlations use pairwise available data.")
    print("- Compare sample sizes before interpreting rho changes.")
    print("- A changed correlation does not prove exposure caused the change.")
    print("- Per-player-play rates are not snap rates.")
    print("- Observed-record rates are conditional on field population.")
    print("- OL pressure and sack-allowed outcomes are adverse outcomes.")
    print("- No causal or statistical-significance claims are made.")
    print("- No source data modified.")


if __name__ == "__main__":
    main()
