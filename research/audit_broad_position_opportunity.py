
import pandas as pd

players = pd.read_csv("players.csv")
career = pd.read_csv("player_career_successes.csv")
combine = pd.read_csv("combine_results.csv")

# Merge all three datasets
df = players.merge(
    career,
    on="nfl_id",
    validate="one_to_one"
)

df = df.merge(
    combine[["nfl_id", "combine_position"]],
    on="nfl_id",
    validate="one_to_one"
)

# Check completeness
if df["combine_position"].isna().any():
    raise ValueError("Missing combine position mappings.")

# Calculate total snaps
snap_cols = [
    "career_offensive_snaps",
    "career_defensive_snaps",
    "career_special_teams_snaps"
]

df["total_snaps"] = df[snap_cols].sum(axis=1)

metrics = snap_cols + [
    "total_snaps",
    "career_games_active",
    "career_games_started"
]

# Summarize by year and broad position
summary = df.groupby(
    ["draft_year", "combine_position"]
)[metrics].agg(
    ["count", "mean", "median",
     lambda x: x.quantile(0.25),
     lambda x: x.quantile(0.75),
     lambda x: x.quantile(0.90)]
)

summary.columns = [
    f"{metric}_{stat if isinstance(stat, str) else name}"
    for metric, stat in summary.columns
    for name in ([stat] if isinstance(stat, str) else
                 [{0: "p25", 1: "p75", 2: "p90"}.get(
                     i, "quantile"
                 )])
]

summary = summary.reset_index()

summary.to_csv(
    "broad_position_opportunity_distribution.csv",
    index=False
)

# Detailed position composition
composition = df.groupby(
    ["draft_year", "combine_position", "nfl_position"]
).size().reset_index(name="players")

composition.to_csv(
    "broad_position_roster_composition.csv",
    index=False
)

print("\n===== BROAD POSITION DISTRIBUTIONS =====")
print(summary.to_string(index=False))

print("\n===== ROSTER POSITION COMPOSITION =====")
print(composition.to_string(index=False))

print("\nAudit completed.")
