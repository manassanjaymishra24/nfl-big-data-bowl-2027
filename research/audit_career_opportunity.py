
import pandas as pd

# Load the datasets
players = pd.read_csv("players.csv")
career = pd.read_csv("player_career_successes.csv")

# Identify the roster position column
position_col = "nfl_position"

if position_col not in players.columns:
    print("Available players.csv columns:")
    print(players.columns.tolist())
    raise ValueError("Position column not found. Check the column name.")

# Merge roster and career information
df = players.merge(
    career,
    on="nfl_id",
    how="left",
    validate="one_to_one"
)

# Check merge completeness
print("Total players:", len(df))
print("Missing career records:", df["career_offensive_snaps"].isna().sum())

# Calculate total career snaps
snap_cols = [
    "career_offensive_snaps",
    "career_defensive_snaps",
    "career_special_teams_snaps"
]

df["total_snaps"] = df[snap_cols].sum(axis=1)

# Identify participation
df["zero_total_snaps"] = df["total_snaps"] == 0
df["zero_active_games"] = df["career_games_active"] == 0

# Group-level audit
group_cols = ["draft_year", position_col]

summary = df.groupby(group_cols).agg(
    players=("nfl_id", "count"),

    zero_active_games=("zero_active_games", "sum"),
    zero_total_snaps=("zero_total_snaps", "sum"),

    avg_total_snaps=("total_snaps", "mean"),
    median_total_snaps=("total_snaps", "median"),
    p25_total_snaps=("total_snaps", lambda x: x.quantile(0.25)),
    p75_total_snaps=("total_snaps", lambda x: x.quantile(0.75)),
    p90_total_snaps=("total_snaps", lambda x: x.quantile(0.90)),

    avg_games_active=("career_games_active", "mean"),
    median_games_active=("career_games_active", "median"),

    avg_games_started=("career_games_started", "mean"),
    median_games_started=("career_games_started", "median")
).reset_index()

# Draft-year summary
year_summary = df.groupby("draft_year").agg(
    players=("nfl_id", "count"),
    zero_active_games=("zero_active_games", "sum"),
    zero_total_snaps=("zero_total_snaps", "sum"),
    avg_total_snaps=("total_snaps", "mean"),
    median_total_snaps=("total_snaps", "median"),
    avg_games_active=("career_games_active", "mean"),
    median_games_active=("career_games_active", "median")
).reset_index()

# Save results
summary.to_csv("career_opportunity_by_position_year.csv", index=False)
year_summary.to_csv("career_opportunity_by_year.csv", index=False)

print("\n===== BY DRAFT YEAR AND POSITION =====")
print(summary.to_string(index=False))

print("\n===== BY DRAFT YEAR =====")
print(year_summary.to_string(index=False))

print("\nAudit files saved successfully.")
