
import pandas as pd

# Load datasets
players = pd.read_csv("players.csv")
career = pd.read_csv("player_career_successes.csv")

# Merge
df = players.merge(
    career,
    on="nfl_id",
    how="left",
    validate="one_to_one"
)

# Required columns
snap_cols = [
    "career_offensive_snaps",
    "career_defensive_snaps",
    "career_special_teams_snaps"
]

other_cols = [
    "career_games_active",
    "career_games_started"
]

required = [
    "nfl_id",
    "draft_year",
    "nfl_position"
] + snap_cols + other_cols

missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

if df[required].isna().any().any():
    raise ValueError("Missing values found. Investigate before analysis.")

# Total snaps
df["total_snaps"] = df[snap_cols].sum(axis=1)

metrics = snap_cols + [
    "total_snaps",
    "career_games_active",
    "career_games_started"
]

# Build position-year summaries
results = []

for (year, position), group in df.groupby(
    ["draft_year", "nfl_position"]
):

    row = {
        "draft_year": year,
        "nfl_position": position,
        "players": len(group),
        "small_sample": len(group) < 10
    }

    for metric in metrics:
        values = group[metric]

        row[f"{metric}_zero_count"] = (values == 0).sum()
        row[f"{metric}_mean"] = values.mean()
        row[f"{metric}_median"] = values.median()
        row[f"{metric}_p25"] = values.quantile(0.25)
        row[f"{metric}_p75"] = values.quantile(0.75)
        row[f"{metric}_p90"] = values.quantile(0.90)

    results.append(row)

summary = pd.DataFrame(results)

summary = summary.sort_values(
    ["draft_year", "nfl_position"]
)

summary.to_csv(
    "position_year_opportunity_distribution.csv",
    index=False
)

# Print important results
print("\n===== POSITION-YEAR OPPORTUNITY DISTRIBUTIONS =====")
print(summary.to_string(index=False))

print("\n===== SMALL SAMPLE GROUPS =====")
print(
    summary[summary["small_sample"]][
        ["draft_year", "nfl_position", "players"]
    ].to_string(index=False)
)

print("\n===== SNAP COMPONENT ZERO COUNTS =====")

for metric in snap_cols:
    print(f"\n{metric}")
    print(
        df.groupby(["draft_year", "nfl_position"])[metric]
        .agg(
            players="count",
            zero_count=lambda x: (x == 0).sum()
        )
        .to_string()
    )

print("\nAudit completed.")
print("Output: position_year_opportunity_distribution.csv")
