
import pandas as pd

CASES = [
    {
        "file": "game_tracking_2024.csv",
        "game_id": 2024101300,
        "play_id": 243,
        "nfl_id": 57144,
    },
    {
        "file": "game_tracking_2025.csv",
        "game_id": 2025101205,
        "play_id": 1289,
        "nfl_id": 57155,
    },
]

COLUMNS = [
    "game_id", "play_id", "nfl_id", "time",
    "x", "y", "s", "a", "dis", "o", "dir", "event"
]

for case in CASES:
    print("\n" + "=" * 70)
    print(case["file"], case["game_id"], case["play_id"], case["nfl_id"])

    parts = []

    for chunk in pd.read_csv(
        case["file"],
        usecols=COLUMNS,
        chunksize=200_000,
    ):
        selected = chunk[
            (chunk["game_id"] == case["game_id"])
            & (chunk["play_id"] == case["play_id"])
            & (chunk["nfl_id"] == case["nfl_id"])
        ]

        if not selected.empty:
            parts.append(selected)

    if parts:
        result = pd.concat(parts).sort_values("time")
        print(result.to_string(index=False))

        output = (
            case["file"].replace(".csv", "")
            + f"_game{case['game_id']}_play{case['play_id']}"
            + f"_player{case['nfl_id']}.csv"
        )
        result.to_csv(output, index=False)
        print(f"\nSaved sequence: {output}")
    else:
        print("No matching records found.")
