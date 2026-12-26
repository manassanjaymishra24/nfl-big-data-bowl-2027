
import pandas as pd

PLAY_FILE = "player_play.csv"
PLAYERS_FILE = "players.csv"
GAMES_FILE = "games.csv"

players = pd.read_csv(PLAYERS_FILE, dtype={"nfl_id": "string"})
games = pd.read_csv(GAMES_FILE, dtype={"game_id": "string"})

players["nfl_id"] = players["nfl_id"].str.strip()
games["game_id"] = games["game_id"].str.strip()

seen_players = set()
seen_games = set()
rows_by_game = {}
rows_by_player = {}

for chunk in pd.read_csv(
    PLAY_FILE,
    chunksize=50_000,
    dtype={"nfl_id": "string", "game_id": "string"}
):
    chunk["nfl_id"] = chunk["nfl_id"].str.strip()
    chunk["game_id"] = chunk["game_id"].str.strip()

    seen_players.update(chunk["nfl_id"].dropna().unique())
    seen_games.update(chunk["game_id"].dropna().unique())

    rows_by_game.update(
        chunk["game_id"].value_counts().to_dict()
    )

    counts = chunk["nfl_id"].value_counts()
    for player_id, count in counts.items():
        rows_by_player[player_id] = (
            rows_by_player.get(player_id, 0) + int(count)
        )

missing_games = games[~games["game_id"].isin(seen_games)]

print("========== MISSING GAMES ==========")
print("Number of games absent from player_play:", len(missing_games))
print(missing_games.to_string(index=False))

print("\n========== PLAYERS ABSENT ==========")
missing_players = players[~players["nfl_id"].isin(seen_players)]
print("Players with no player_play rows:", len(missing_players))
print(
    missing_players[
        ["nfl_id", "display_name", "draft_year", "nfl_position",
         "draft_overall_pick"]
    ].sort_values(["draft_year", "nfl_position"]).to_string(index=False)
)

print("\n========== ROW COUNTS BY COHORT ==========")
players["player_play_rows"] = (
    players["nfl_id"].map(rows_by_player).fillna(0).astype(int)
)

print(
    players.groupby("draft_year")["player_play_rows"]
    .agg(["count", "sum", "mean", "median", "min", "max"])
    .to_string()
)

print("\n========== AUDIT COMPLETE ==========")
