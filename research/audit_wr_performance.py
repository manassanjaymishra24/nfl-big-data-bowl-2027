
import pandas as pd

# Load datasets
player_play = pd.read_csv("player_play.csv")
games = pd.read_csv("games.csv")
combine = pd.read_csv("combine_results.csv")

# Select the WR Combine cohort
wr_ids = combine.loc[
    combine["combine_position"] == "WR",
    ["nfl_id", "combine_position"]
]

# Attach WR classification to player-play records
df = player_play.merge(
    wr_ids,
    on="nfl_id",
    how="inner",
    validate="many_to_one"
)

# Attach NFL season
df = df.merge(
    games[["game_id", "season"]],
    on="game_id",
    how="left",
    validate="many_to_one"
)

if df["season"].isna().any():
    raise ValueError("Some WR player-play rows have no matching game season.")

# Candidate performance fields to audit
metrics = [
    "rec_yards",
    "yards_after_catch",
    "route_ran",
    "separation_at_pass_forward",
    "pass_result",
    "pass_length"
]

required = ["target"] + metrics

missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing expected columns: {missing}")

# Normalize target indicator for counting
target_values = df["target"].astype("string").str.lower().str.strip()

df["is_targeted"] = target_values.isin(
    ["true", "1", "yes", "y"]
)

# ------------------------------------------------
# 1. Overall WR cohort summary
# ------------------------------------------------

print("\n===== WR COHORT =====")
print("WR players in Combine dataset:", len(wr_ids))
print("WR player-play rows:", len(df))
print("Unique WR players with player-play records:", df["nfl_id"].nunique())

# ------------------------------------------------
# 2. Coverage by season and target status
# ------------------------------------------------

coverage = []

for (season, targeted), group in df.groupby(
    ["season", "is_targeted"]
):
    row = {
        "season": season,
        "is_targeted": targeted,
        "player_play_rows": len(group),
        "unique_players": group["nfl_id"].nunique()
    }

    for metric in metrics:
        row[f"{metric}_nonmissing"] = group[metric].notna().sum()
        row[f"{metric}_missing"] = group[metric].isna().sum()
        row[f"{metric}_coverage_pct"] = (
            group[metric].notna().mean() * 100
        )

    coverage.append(row)

coverage_df = pd.DataFrame(coverage)

coverage_df.to_csv(
    "wr_performance_field_coverage.csv",
    index=False
)

# ------------------------------------------------
# 3. Target involvement by season
# ------------------------------------------------

target_summary = df.groupby("season").agg(
    player_play_rows=("nfl_id", "size"),
    unique_players=("nfl_id", "nunique"),
    targeted_rows=("is_targeted", "sum")
).reset_index()

target_summary["targeted_row_pct"] = (
    target_summary["targeted_rows"] /
    target_summary["player_play_rows"] * 100
)

target_summary.to_csv(
    "wr_target_involvement_audit.csv",
    index=False
)

# ------------------------------------------------
# 4. Receiving outcome distribution
# ------------------------------------------------

targeted_df = df[df["is_targeted"]].copy()

receiving_summary = targeted_df.groupby("season").agg(
    targeted_rows=("nfl_id", "size"),
    unique_targeted_players=("nfl_id", "nunique"),
    rows_with_rec_yards=("rec_yards", "count"),
    rows_with_yac=("yards_after_catch", "count"),
    rows_with_separation=("separation_at_pass_forward", "count")
).reset_index()

receiving_summary.to_csv(
    "wr_targeted_play_coverage.csv",
    index=False
)

# ------------------------------------------------
# 5. Target outcomes
# ------------------------------------------------

print("\n===== TARGET VALUES =====")
print(df["target"].value_counts(dropna=False).to_string())

print("\n===== PASS RESULT DISTRIBUTION ON TARGETED ROWS =====")
print(
    targeted_df["pass_result"]
    .value_counts(dropna=False)
    .to_string()
)

# ------------------------------------------------
# 6. Position labels recorded during NFL plays
# ------------------------------------------------

print("\n===== WR COHORT LINED-UP POSITION DISTRIBUTION =====")
print(
    df["lined_up_position"]
    .value_counts(dropna=False)
    .to_string()
)

# ------------------------------------------------
# 7. Print summaries
# ------------------------------------------------

print("\n===== FIELD COVERAGE BY SEASON AND TARGET STATUS =====")
print(coverage_df.to_string(index=False))

print("\n===== TARGET INVOLVEMENT BY SEASON =====")
print(target_summary.to_string(index=False))

print("\n===== TARGETED PLAY COVERAGE =====")
print(receiving_summary.to_string(index=False))

print("\nAudit completed successfully.")
print("Three CSV files saved.")
