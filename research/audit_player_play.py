
import pandas as pd
from collections import Counter

FILE = "player_play.csv"
PLAYERS_FILE = "players.csv"
GAMES_FILE = "games.csv"
CHUNK_SIZE = 50_000

# Load reference tables for ID validation.
players = pd.read_csv(PLAYERS_FILE, dtype={"nfl_id": "string"})
games = pd.read_csv(GAMES_FILE, dtype={"game_id": "string"})

player_ids = set(players["nfl_id"].dropna().str.strip())
game_seasons = dict(zip(
    games["game_id"].str.strip(),
    games["season"]
))

print("Reference players:", len(player_ids))
print("Reference games:", len(game_seasons))

# Audit counters.
total_rows = 0
columns = None
missing_counts = Counter()
exact_row_hashes = set()
duplicate_exact_rows = 0
player_play_keys = set()
duplicate_player_play_keys = 0

all_player_ids = set()
all_game_ids = set()
unique_game_play_pairs = set()

unmatched_player_rows = 0
unmatched_game_rows = 0
missing_player_id_rows = 0
missing_game_id_rows = 0
season_counts = Counter()
position_counts = Counter()

# Useful columns for checking category distributions.
category_columns = [
    "lined_up_position",
    "pass_result",
    "route_ran",
    "target",
    "fumble",
    "fumble_lost",
    "sack",
    "tackle",
    "play_nullified_by_penalty",
]

category_counts = {col: Counter() for col in category_columns}

for chunk in pd.read_csv(
    FILE,
    chunksize=CHUNK_SIZE,
    dtype={"game_id": "string", "nfl_id": "string"}
):
    total_rows += len(chunk)

    if columns is None:
        columns = list(chunk.columns)

    # Count missing values.
    missing_counts.update(chunk.isna().sum().to_dict())

    # Normalize IDs for comparison.
    chunk["game_id"] = chunk["game_id"].str.strip()
    chunk["nfl_id"] = chunk["nfl_id"].str.strip()

    missing_game_id_rows += int(chunk["game_id"].isna().sum())
    missing_player_id_rows += int(chunk["nfl_id"].isna().sum())

    # Validate game IDs and player IDs.
    valid_game = chunk["game_id"].isin(game_seasons)
    valid_player = chunk["nfl_id"].isin(player_ids)

    unmatched_game_rows += int(
        (chunk["game_id"].notna() & ~valid_game).sum()
    )
    unmatched_player_rows += int(
        (chunk["nfl_id"].notna() & ~valid_player).sum()
    )

    all_game_ids.update(chunk["game_id"].dropna().unique())
    all_player_ids.update(chunk["nfl_id"].dropna().unique())

    # Count unique game-play combinations.
    pairs = chunk[["game_id", "play_id"]].dropna().drop_duplicates()
    unique_game_play_pairs.update(
        zip(pairs["game_id"].astype(str), pairs["play_id"].astype(str))
    )

    # Audit the expected player-play key.
    # Repeated keys are flagged for investigation, not automatically errors.
    keyed = chunk.dropna(subset=["game_id", "play_id", "nfl_id"])

    for key in zip(
        keyed["game_id"].astype(str),
        keyed["play_id"].astype(str),
        keyed["nfl_id"].astype(str)
    ):
        if key in player_play_keys:
            duplicate_player_play_keys += 1
        else:
            player_play_keys.add(key)

    # Exact duplicate-row audit using row hashes.
    hashes = pd.util.hash_pandas_object(chunk, index=False)
    for value in hashes:
        h = int(value)
        if h in exact_row_hashes:
            duplicate_exact_rows += 1
        else:
            exact_row_hashes.add(h)

    # Map rows to NFL season using games.csv.
    valid_rows = chunk[chunk["game_id"].isin(game_seasons)]
    for game_id in valid_rows["game_id"]:
        season_counts[game_seasons[game_id]] += 1

    # Category distributions.
    for col in category_columns:
        if col in chunk.columns:
            category_counts[col].update(
                chunk[col].fillna("<MISSING>").astype(str).value_counts().to_dict()
            )

print("\n========== PLAYER_PLAY AUDIT ==========")
print("Total rows:", total_rows)
print("Number of columns:", len(columns))
print("Columns:")
print(columns)

print("\n--- Missing values ---")
for col in columns:
    count = missing_counts[col]
    pct = 100 * count / total_rows if total_rows else 0
    print(f"{col}: {count} missing ({pct:.2f}%)")

print("\n--- ID coverage ---")
print("Unique player IDs in file:", len(all_player_ids))
print("Unique game IDs in file:", len(all_game_ids))
print("Unique game-play pairs:", len(unique_game_play_pairs))
print("Rows with missing nfl_id:", missing_player_id_rows)
print("Rows with missing game_id:", missing_game_id_rows)
print("Rows with unmatched player IDs:", unmatched_player_rows)
print("Rows with unmatched game IDs:", unmatched_game_rows)

print("\n--- Duplicate checks ---")
print("Unique non-null (game_id, play_id, nfl_id) keys:", len(player_play_keys))
print("Repeated player-play keys after first occurrence:", duplicate_player_play_keys)
print("Repeated exact rows after first occurrence:", duplicate_exact_rows)

print("\n--- Rows by NFL season ---")
for season, count in sorted(season_counts.items()):
    print(f"{season}: {count}")

print("\n--- Category distributions ---")
for col, counts in category_counts.items():
    print(f"\n{col}:")
    for value, count in counts.most_common(30):
        print(f"  {value}: {count}")

print("\n========== AUDIT COMPLETE ==========")
