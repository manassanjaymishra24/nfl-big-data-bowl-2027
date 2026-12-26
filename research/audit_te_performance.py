
import pandas as pd

combine = pd.read_csv("combine_results.csv")
players = pd.read_csv("players.csv")
plays = pd.read_csv("player_play.csv")
games = pd.read_csv("games.csv")

# Get Combine TE players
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

print("===== TE COHORT =====")
print("Combine TE players:", len(te_ids))
print("Unique TE players with play records:", te["nfl_id"].nunique())
print("Total TE player-play rows:", len(te))

print("\n===== LINED-UP POSITION =====")
print(te["lined_up_position"].value_counts(dropna=False))

print("\n===== TARGET DISTRIBUTION =====")
print(te["target"].value_counts(dropna=False))

print("\n===== PASS RESULT DISTRIBUTION =====")
print(te["pass_result"].value_counts(dropna=False))

print("\n===== SEASON DISTRIBUTION =====")
print(te.groupby("season").agg(
    rows=("nfl_id", "size"),
    players=("nfl_id", "nunique"),
    targeted_rows=("target", "sum")
))

# Inspect relevant fields
fields = [
    "route_ran",
    "target",
    "pass_result",
    "rec_yards",
    "yards_after_catch",
    "separation_at_pass_forward",
    "receiver_alignment",
    "lined_up_position",
    "player_get_off",
    "pass_rushers_encountered",
    "unblocked_pressure",
    "coverage_assignment"
]

print("\n===== FIELD COVERAGE =====")

for col in fields:
    if col in te.columns:
        print(
            f"{col}: "
            f"{te[col].notna().sum()} populated / "
            f"{te[col].isna().sum()} missing"
        )

te.to_csv("te_performance_audit_data.csv", index=False)

print("\nAudit completed.")
