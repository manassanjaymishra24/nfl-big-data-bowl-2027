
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

fields = [
    "team_coverage_man_zone",
    "team_coverage_type",
    "blitzing",
    "unblocked_pressure",
    "quick_pressure",
    "sack",
    "time_to_pressure",
    "coverage_assignment",
    "coverage_assignment_at_snap",
    "tackle",
    "tackle_for_loss",
    "caused_forced_fumble",
    "recovered_fumble"
]

print("===== FIELD VALUE DISTRIBUTIONS =====")

for col in fields:
    print(f"\n--- {col} ---")
    print(db[col].value_counts(dropna=False).head(20))

print("\n===== FIELD COVERAGE BY SEASON (%) =====")

for col in fields:
    coverage = (
        db.groupby("season")[col]
        .apply(lambda x: x.notna().mean() * 100)
    )

    print(f"\n{col}")
    print(coverage.round(2))

print("\n===== FIELD COVERAGE BY LINED-UP POSITION (%) =====")

for col in fields:
    coverage = (
        db.groupby("lined_up_position", dropna=False)[col]
        .apply(lambda x: x.notna().mean() * 100)
    )

    print(f"\n{col}")
    print(coverage.round(2).sort_values(ascending=False))

print("\n===== DEFENSIVE FIELD CO-OCCURRENCE =====")

selected = [
    "blitzing",
    "unblocked_pressure",
    "sack",
    "coverage_assignment",
    "tackle",
    "tackle_for_loss",
    "caused_forced_fumble",
    "recovered_fumble"
]

print(
    db[selected].notna()
    .astype(int)
    .corr()
    .round(2)
)

db.to_csv("db_defensive_fields_audit_data.csv", index=False)

print("\nAudit completed.")
