
import pandas as pd

combine = pd.read_csv("combine_results.csv")
plays = pd.read_csv("player_play.csv")
games = pd.read_csv("games.csv")

# Get DL cohort
dl_ids = combine.loc[
    combine["combine_position"] == "DL", "nfl_id"
]

dl = plays[plays["nfl_id"].isin(dl_ids)].copy()

# Attach actual NFL season
dl = dl.merge(
    games[["game_id", "season"]],
    on="game_id",
    how="left",
    validate="many_to_one"
)

print("===== DL COHORT =====")
print("Combine DL players:", len(dl_ids))
print("Unique DL players in player_play:", dl["nfl_id"].nunique())
print("Total player-play rows:", len(dl))
print("DL players without player_play records:",
      len(set(dl_ids) - set(dl["nfl_id"])))

print("\n===== ROWS BY SEASON =====")
print(dl.groupby("season").agg(
    rows=("nfl_id", "size"),
    players=("nfl_id", "nunique"),
    games=("game_id", "nunique")
))

print("\n===== LINED-UP POSITION =====")
print(dl["lined_up_position"].value_counts(dropna=False))

print("\n===== TARGET DISTRIBUTION =====")
print(dl["target"].value_counts(dropna=False))

print("\n===== PASS RESULT DISTRIBUTION =====")
print(dl["pass_result"].value_counts(dropna=False))

# Inspect defensive and pass-rush fields
defensive_fields = [
    col for col in dl.columns
    if any(term in col.lower() for term in [
        "tackle", "interception", "coverage", "defender",
        "pass_breakup", "pressure", "sack", "blitz",
        "forced_fumble", "fumble", "missed"
    ])
]

print("\n===== DEFENSIVE FIELD COVERAGE =====")

for col in defensive_fields:
    populated = dl[col].notna().sum()
    missing = dl[col].isna().sum()

    print(
        f"{col}: populated={populated}, "
        f"missing={missing}, "
        f"coverage={populated / len(dl) * 100:.2f}%"
    )

print("\n===== TARGETED RECORDS BY SEASON =====")
print(pd.crosstab(dl["season"], dl["target"], dropna=False))

dl.to_csv("dl_performance_audit_data.csv", index=False)

print("\nAudit completed.")
