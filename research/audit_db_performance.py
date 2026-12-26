
import pandas as pd

combine = pd.read_csv("combine_results.csv")
plays = pd.read_csv("player_play.csv")
games = pd.read_csv("games.csv")

# Get DB cohort from Combine data
db_ids = combine.loc[
    combine["combine_position"] == "DB", "nfl_id"
]

db = plays[plays["nfl_id"].isin(db_ids)].copy()

# Attach actual NFL season
db = db.merge(
    games[["game_id", "season"]],
    on="game_id",
    how="left",
    validate="many_to_one"
)

print("===== DB COHORT =====")
print("Combine DB players:", len(db_ids))
print("Unique DB players in player_play:", db["nfl_id"].nunique())
print("Total player-play rows:", len(db))
print("DB players without player_play records:",
      len(set(db_ids) - set(db["nfl_id"])))

print("\n===== ROWS BY SEASON =====")
print(db.groupby("season").agg(
    rows=("nfl_id", "size"),
    players=("nfl_id", "nunique"),
    games=("game_id", "nunique")
))

print("\n===== LINED-UP POSITION =====")
print(db["lined_up_position"].value_counts(dropna=False))

print("\n===== TARGET DISTRIBUTION =====")
print(db["target"].value_counts(dropna=False))

print("\n===== PASS RESULT DISTRIBUTION =====")
print(db["pass_result"].value_counts(dropna=False))

# Inspect defensive-related fields
defensive_fields = [
    col for col in db.columns
    if any(term in col.lower() for term in [
        "tackle", "interception", "coverage", "defender",
        "pass_breakup", "pressure", "sack", "blitz",
        "forced_fumble", "fumble", "missed"
    ])
]

print("\n===== DEFENSIVE FIELD COVERAGE =====")
for col in defensive_fields:
    populated = db[col].notna().sum()
    missing = db[col].isna().sum()

    print(
        f"{col}: populated={populated}, "
        f"missing={missing}, "
        f"coverage={populated / len(db) * 100:.2f}%"
    )

print("\n===== TARGETED RECORDS BY SEASON =====")
print(pd.crosstab(db["season"], db["target"], dropna=False))

# Preserve the filtered records for later inspection
db.to_csv("db_performance_audit_data.csv", index=False)

print("\nAudit completed.")
