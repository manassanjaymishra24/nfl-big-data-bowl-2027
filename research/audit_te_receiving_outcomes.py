
import pandas as pd

combine = pd.read_csv("combine_results.csv")
plays = pd.read_csv("player_play.csv")
games = pd.read_csv("games.csv")

# Identify Combine TE players
te_ids = combine.loc[
    combine["combine_position"] == "TE", "nfl_id"
]

te = plays[plays["nfl_id"].isin(te_ids)].copy()

# Map actual NFL season
te = te.merge(
    games[["game_id", "season"]],
    on="game_id",
    how="left",
    validate="many_to_one"
)

# Normalize target values
te["target_bool"] = (
    te["target"].astype(str).str.lower() == "true"
)

print("===== TARGET BY PASS RESULT =====")

print(
    pd.crosstab(
        te["target_bool"],
        te["pass_result"],
        dropna=False
    )
)

print("\n===== RECEIVING OUTCOME COVERAGE BY PASS RESULT =====")

outcomes = te.groupby(
    "pass_result",
    dropna=False
).agg(
    rows=("nfl_id", "size"),
    players=("nfl_id", "nunique"),
    rec_yards_present=("rec_yards", "count"),
    yac_present=("yards_after_catch", "count"),
    separation_present=("separation_at_pass_forward", "count")
)

print(outcomes)

print("\n===== RECEIVING OUTCOME COVERAGE BY TARGET =====")

target_coverage = te.groupby("target_bool").agg(
    rows=("nfl_id", "size"),
    rec_yards_present=("rec_yards", "count"),
    yac_present=("yards_after_catch", "count"),
    separation_present=("separation_at_pass_forward", "count")
)

print(target_coverage)

print("\n===== RECEIVING YARDS SUMMARY =====")

print(te["rec_yards"].describe())

print("\nNegative receiving yards:",
      (te["rec_yards"] < 0).sum())

print("\n===== YAC SUMMARY =====")

print(te["yards_after_catch"].describe())

print("\nNegative YAC:",
      (te["yards_after_catch"] < 0).sum())

print("\n===== OUTCOME COVERAGE BY SEASON =====")

season_coverage = te.groupby("season").agg(
    rows=("nfl_id", "size"),
    targeted_rows=("target_bool", "sum"),
    rec_yards_present=("rec_yards", "count"),
    yac_present=("yards_after_catch", "count")
)

print(season_coverage)

outcomes.to_csv("te_receiving_outcome_by_pass_result.csv")
target_coverage.to_csv("te_receiving_outcome_by_target.csv")
season_coverage.to_csv("te_receiving_outcome_by_season.csv")

print("\nAudit completed.")
