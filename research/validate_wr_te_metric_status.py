
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

metrics = pd.read_csv(
    BASE_DIR / "wr_te_player_season_metrics.csv"
)

def classify(row):
    if row["c_target_count"] == 0:
        return "NO_C_CODED_TARGETS"

    if row["rec_yards_record_count"] == 0:
        return "C_TARGETS_WITHOUT_RECEIVING_OUTCOMES"

    if row["rec_yards_record_count"] < row["c_target_count"]:
        return "PARTIAL_RECEIVING_OUTCOMES"

    return "COMPLETE_RECEIVING_OUTCOMES"

metrics["receiving_data_status"] = metrics.apply(
    classify,
    axis=1
)

print("\n========== RECEIVING DATA STATUS ==========")

print(
    metrics.groupby(
        ["combine_position", "receiving_data_status"]
    ).size()
)

print("\n========== RECORDS WITHOUT RECEIVING OUTCOMES ==========")

print(
    metrics[
        metrics["receiving_data_status"] !=
        "COMPLETE_RECEIVING_OUTCOMES"
    ][
        [
            "nfl_id",
            "season",
            "combine_position",
            "player_play_records",
            "target_count",
            "c_target_count",
            "rec_yards_record_count",
            "total_recorded_rec_yards"
        ]
    ].to_string(index=False)
)

print("\n========== FINAL CHECK ==========")

print(
    "Total player-season records:",
    len(metrics)
)

print(
    "Status missing:",
    metrics["receiving_data_status"].isna().sum()
)

print("\nValidation completed.")
