
import pandas as pd

GAMES_FILE = "games.csv"
TRACKING_FILES = [
    "game_tracking_2023.csv",
    "game_tracking_2024.csv",
    "game_tracking_2025.csv",
]

games = pd.read_csv(GAMES_FILE, dtype={"game_id": "string"})
games["game_id"] = games["game_id"].str.strip()

tracking_games = set()

for filename in TRACKING_FILES:
    found_in_file = set()

    for chunk in pd.read_csv(
        filename,
        usecols=["game_id"],
        dtype={"game_id": "string"},
        chunksize=250_000
    ):
        found_in_file.update(chunk["game_id"].dropna().str.strip().unique())

    print(f"{filename}: {len(found_in_file)} unique games")
    tracking_games.update(found_in_file)

missing = games[~games["game_id"].isin(tracking_games)]

print("\nTotal games in games.csv:", games["game_id"].nunique())
print("Total unique games in tracking files:", len(tracking_games))
print("Games absent from all tracking files:", len(missing))

if not missing.empty:
    print("\nMissing games by season:")
    print(missing.groupby(["season", "season_type"]).size().to_string())

    print("\nMissing-game details:")
    print(
        missing[
            ["game_id", "season", "season_type", "week",
             "home_team_abbr", "visitor_team_abbr"]
        ].sort_values(["season", "week"]).to_string(index=False)
    )

print("\nGames in tracking but not in games.csv:",
      len(tracking_games - set(games["game_id"])))

print("\nAUDIT COMPLETE")
