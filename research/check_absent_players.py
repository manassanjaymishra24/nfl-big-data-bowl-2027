
import pandas as pd

PLAYERS_FILE = "players.csv"
CAREER_FILE = "player_career_successes.csv"
PLAY_FILE = "player_play.csv"

players = pd.read_csv(PLAYERS_FILE)
career = pd.read_csv(CAREER_FILE)

# Find players who have no rows in player_play.csv.
seen_ids = set()

for chunk in pd.read_csv(
    PLAY_FILE,
    usecols=["nfl_id"],
    chunksize=50_000
):
    seen_ids.update(chunk["nfl_id"].dropna().astype(str).str.strip())

players["nfl_id"] = players["nfl_id"].astype(str).str.strip()
career["nfl_id"] = career["nfl_id"].astype(str).str.strip()

absent = players[~players["nfl_id"].isin(seen_ids)].copy()

columns = [
    "nfl_id",
    "career_offensive_snaps",
    "career_defensive_snaps",
    "career_special_teams_snaps",
    "career_games_active",
    "career_games_started",
]

absent = absent.merge(
    career[columns],
    on="nfl_id",
    how="left",
    validate="one_to_one"
)

print("Players absent from player_play:", len(absent))
print(
    absent[
        [
            "nfl_id",
            "display_name",
            "draft_year",
            "nfl_position",
            "career_offensive_snaps",
            "career_defensive_snaps",
            "career_special_teams_snaps",
            "career_games_active",
            "career_games_started",
        ]
    ].sort_values(["draft_year", "nfl_position"]).to_string(index=False)
)

print("\n--- Summary ---")
print("Missing career records:", absent["career_games_active"].isna().sum())
print(
    "Absent players with positive career snaps:",
    (
        absent[
            [
                "career_offensive_snaps",
                "career_defensive_snaps",
                "career_special_teams_snaps",
            ]
        ].fillna(0).sum(axis=1) > 0
    ).sum()
)
print(
    "Absent players with positive active games:",
    (absent["career_games_active"].fillna(0) > 0).sum()
)
