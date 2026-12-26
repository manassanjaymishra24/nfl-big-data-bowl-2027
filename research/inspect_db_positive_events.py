
import pandas as pd

combine = pd.read_csv("combine_results.csv")
plays = pd.read_csv("player_play.csv")
games = pd.read_csv("games.csv")
players = pd.read_csv("players.csv")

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

db = db.merge(
    players[["nfl_id", "display_name", "nfl_position"]],
    on="nfl_id",
    how="left",
    validate="many_to_one"
)

# 1. Positive sack records
print("===== POSITIVE SACK RECORDS =====")

sacks = db[db["sack"].fillna(0) > 0]

print("Count:", len(sacks))

print(sacks[
    [
        "display_name", "nfl_position", "lined_up_position",
        "season", "game_id", "play_id",
        "blitzing", "unblocked_pressure", "sack",
        "time_to_pressure", "quick_pressure",
        "play_description"
    ]
].to_string(index=False))

# 2. Positive unblocked pressure records
print("\n===== UNBLOCKED PRESSURE TRUE =====")

pressure = db[db["unblocked_pressure"] == True]

print("Count:", len(pressure))

print(pressure[
    [
        "display_name", "nfl_position", "lined_up_position",
        "season", "blitzing", "sack",
        "time_to_pressure", "quick_pressure",
        "play_description"
    ]
].head(30).to_string(index=False))

# 3. Tackle = 0 but forced fumble = 1
print("\n===== TACKLE ZERO, FORCED FUMBLE ONE =====")

unusual = db[
    (db["tackle"] == 0) &
    (db["caused_forced_fumble"] == 1)
]

print("Count:", len(unusual))

print(unusual[
    [
        "display_name", "nfl_position", "lined_up_position",
        "season", "game_id", "play_id",
        "tackle", "tackle_for_loss",
        "caused_forced_fumble", "recovered_fumble",
        "play_description"
    ]
].to_string(index=False))

# 4. Save positive-event records
positive = db[
    (db["sack"].fillna(0) > 0) |
    (db["unblocked_pressure"] == True) |
    (db["quick_pressure"] == True) |
    (db["tackle"] == 1) |
    (db["tackle_for_loss"] == True) |
    (db["caused_forced_fumble"] == 1) |
    (db["recovered_fumble"] == True)
]

positive.to_csv("db_positive_defensive_events.csv", index=False)

print("\nSaved db_positive_defensive_events.csv")
print("Audit completed.")
