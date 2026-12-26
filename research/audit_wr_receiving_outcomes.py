
import pandas as pd

plays = pd.read_csv("player_play.csv")
combine = pd.read_csv("combine_results.csv")

wr_ids = combine.loc[
    combine["combine_position"] == "WR",
    "nfl_id"
]

df = plays[plays["nfl_id"].isin(wr_ids)].copy()

target_values = (
    df["target"].astype("string").str.lower().str.strip()
)

df = df[target_values.isin(["true", "1", "yes", "y"])]

# Inspect outcomes and receiving fields
summary = df.groupby("pass_result", dropna=False).agg(
    rows=("nfl_id", "size"),
    players=("nfl_id", "nunique"),
    rec_yards_present=("rec_yards", "count"),
    yac_present=("yards_after_catch", "count"),
    separation_present=("separation_at_pass_forward", "count")
).reset_index()

summary["rec_yards_missing"] = (
    summary["rows"] - summary["rec_yards_present"]
)

summary["yac_missing"] = (
    summary["rows"] - summary["yac_present"]
)

print("\n===== RECEIVING OUTCOME VALIDATION =====")
print(summary.to_string(index=False))

# Inspect receiving-yard values
print("\n===== RECEIVING YARDS DISTRIBUTION =====")
print(df["rec_yards"].describe())

print("\n===== YAC DISTRIBUTION =====")
print(df["yards_after_catch"].describe())

# Check negative values
print("\nNegative receiving yards:",
      (df["rec_yards"] < 0).sum())

print("Negative YAC:",
      (df["yards_after_catch"] < 0).sum())

# Save
summary.to_csv(
    "wr_receiving_outcome_validation.csv",
    index=False
)

print("\nValidation completed.")
