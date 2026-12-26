
import pandas as pd

combine = pd.read_csv("combine_results.csv")
plays = pd.read_csv("player_play.csv")
games = pd.read_csv("games.csv")

db_ids = combine.loc[
    combine["combine_position"] == "DB", "nfl_id"
]

db = plays[plays["nfl_id"].isin(db_ids)].copy()

db = db.merge(
    games[["game_id", "season"]],
    on="game_id",
    how="left",
    validate="many_to_one"
)

# 1. Tackle-related fields on rows where tackle is populated
tackle_fields = [
    "tackle",
    "tackle_for_loss",
    "caused_forced_fumble"
]

print("===== TACKLE FIELD COMBINATIONS =====")

tackle_data = db.loc[
    db["tackle"].notna(), tackle_fields
]

print("Rows with tackle populated:", len(tackle_data))
print(tackle_data.value_counts(dropna=False).to_string())

# 2. Pressure-related field combinations
pressure_fields = [
    "blitzing",
    "unblocked_pressure",
    "sack"
]

print("\n===== PRESSURE FIELD COMBINATIONS =====")

pressure_data = db.loc[
    db[pressure_fields].notna().any(axis=1),
    pressure_fields
]

print("Rows with at least one pressure field:", len(pressure_data))
print(pressure_data.value_counts(dropna=False).to_string())

# 3. Time-to-pressure and quick-pressure relationship
print("\n===== PRESSURE TIMING =====")

timing_fields = [
    "quick_pressure",
    "time_to_pressure"
]

print(db[timing_fields].describe(include="all"))

print("\nQuick pressure by time-to-pressure availability:")
print(pd.crosstab(
    db["quick_pressure"].notna(),
    db["time_to_pressure"].notna()
))

# 4. Defensive fields by season: populated counts and nonzero/true counts
print("\n===== EVENT COUNTS BY SEASON =====")

for col in [
    "tackle",
    "tackle_for_loss",
    "caused_forced_fumble",
    "recovered_fumble",
    "blitzing",
    "unblocked_pressure",
    "sack",
    "quick_pressure"
]:
    print(f"\n--- {col} ---")

    print(db.groupby("season")[col].agg(
        populated="count",
        unique_values="nunique"
    ))

    print(db.groupby("season")[col].value_counts(dropna=False))

print("\nAudit completed.")
