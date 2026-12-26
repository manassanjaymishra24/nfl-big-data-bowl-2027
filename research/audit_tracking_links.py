
import pandas as pd
import json
from pathlib import Path

TRACKING_FILES = [
    "game_tracking_2023.csv",
    "game_tracking_2024.csv",
    "game_tracking_2025.csv",
]

# Load the small reference tables.
players = pd.read_csv(
    "players.csv", usecols=["nfl_id"], dtype={"nfl_id": "string"}
)
games = pd.read_csv(
    "games.csv", usecols=["game_id"], dtype={"game_id": "string"}
)

roster_ids = set(players["nfl_id"].dropna())
game_ids = set(games["game_id"].dropna())

for filename in TRACKING_FILES:
    path = Path(filename)

    if not path.exists():
        print(f"\nFile not found: {filename}")
        continue

    print(f"\nChecking links: {filename}")

    tracked_players = set()
    tracked_games = set()
    unmatched_player_rows = 0
    unmatched_game_rows = 0
    total_rows = 0

    for chunk in pd.read_csv(
        path,
        usecols=["nfl_id", "game_id"],
        dtype={"nfl_id": "string", "game_id": "string"},
        chunksize=500_000,
    ):
        total_rows += len(chunk)

        player_ids = chunk["nfl_id"]
        game_keys = chunk["game_id"]

        tracked_players.update(player_ids.dropna().unique())
        tracked_games.update(game_keys.dropna().unique())

        unmatched_player_rows += (
            player_ids.notna() & ~player_ids.isin(roster_ids)
        ).sum()

        unmatched_game_rows += (
            game_keys.notna() & ~game_keys.isin(game_ids)
        ).sum()

        if total_rows % 2_000_000 == 0:
            print(f"  Checked {total_rows:,} rows...")

    report = {
        "file": filename,
        "total_rows": total_rows,
        "unique_tracked_players": len(tracked_players),
        "players_matching_roster": len(tracked_players & roster_ids),
        "unique_unmatched_players": len(tracked_players - roster_ids),
        "unmatched_player_rows": int(unmatched_player_rows),
        "unique_tracked_games": len(tracked_games),
        "games_matching_reference": len(tracked_games & game_ids),
        "unique_unmatched_games": len(tracked_games - game_ids),
        "unmatched_game_rows": int(unmatched_game_rows),
    }

    output = path.with_suffix(".links.json")
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"Saved: {output}")
