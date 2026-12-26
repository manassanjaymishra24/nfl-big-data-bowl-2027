
import pandas as pd

combine = pd.read_csv("combine_results.csv")
plays = pd.read_csv("player_play.csv")
games = pd.read_csv("games.csv")

ol_ids = combine.loc[
    combine["combine_position"] == "OL", "nfl_id"
]

ol = plays[plays["nfl_id"].isin(ol_ids)].copy()

ol = ol.merge(
    games[["game_id", "season"]],
    on="game_id",
    how="left",
    validate="many_to_one"
)

print("===== OL COHORT =====")
print("Combine OL players:", len(ol_ids))
print("Unique OL players in player_play:", ol["nfl_id"].nunique())
print("Total player-play rows:", len(ol))
print(
    "OL players without player_play records:",
    len(set(ol_ids) - set(ol["nfl_id"]))
)

print("\n===== ROWS BY SEASON =====")
print(
    ol.groupby("season").agg(
        rows=("play_id", "size"),
        players=("nfl_id", "nunique"),
        games=("game_id", "nunique")
    )
)

print("\n===== LINED-UP POSITION =====")
print(ol["lined_up_position"].value_counts(dropna=False))

print("\n===== TARGET DISTRIBUTION =====")
print(ol["target"].value_counts(dropna=False))

print("\n===== PASS RESULT DISTRIBUTION =====")
print(ol["pass_result"].value_counts(dropna=False))

print("\n===== BLOCKING FIELD COVERAGE =====")

keywords = [
    "block", "pressure", "sack", "pass_rusher",
    "tackle", "defender", "assignment",
    "pocket", "protection"
]

blocking_fields = [
    col for col in ol.columns
    if any(word in col.lower() for word in keywords)
]

for col in blocking_fields:
    populated = ol[col].notna().sum()
    coverage = populated / len(ol) * 100

    print(
        f"{col}: populated={populated}, "
        f"missing={len(ol) - populated}, "
        f"coverage={coverage:.2f}%"
    )

print("\n===== SEASON-WISE ROWS =====")
print(ol.groupby(["season", "lined_up_position"]).size())

ol.to_csv("ol_performance_audit_data.csv", index=False)

print("\nAudit completed.")
