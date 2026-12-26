
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

metrics = pd.read_csv(
    BASE_DIR / "wr_te_player_season_metrics.csv"
)

routes = pd.read_csv(
    BASE_DIR / "wr_te_route_counts.csv"
)

alignments = pd.read_csv(
    BASE_DIR / "wr_te_alignment_counts.csv"
)

print("\n========== METRIC TABLE ==========")
print(metrics.shape)
print(metrics.dtypes)

print("\nMissing values:")
print(metrics.isna().sum())

print("\n========== PLAYER-SEASON SUMMARY ==========")

print(
    metrics.groupby(["combine_position", "season"]).agg(
        players=("nfl_id", "nunique"),
        records=("player_play_records", "sum"),
        targets=("target_count", "sum"),
        receiving_yards=("total_recorded_rec_yards", "sum"),
        yac=("total_recorded_yac", "sum")
    )
)

print("\n========== ROUTE TABLE ==========")
print("Shape:", routes.shape)
print("Unique players:", routes["nfl_id"].nunique())
print("Missing route labels:",
      routes["route_ran"].isna().sum())

print("\n========== ALIGNMENT TABLE ==========")
print("Shape:", alignments.shape)
print("Unique players:", alignments["nfl_id"].nunique())
print("Missing alignment labels:",
      alignments["lined_up_position"].isna().sum())

print("\n========== SAMPLE PLAYER RECORDS ==========")
print(metrics.head(10).to_string(index=False))

print("\nInspection completed.")
