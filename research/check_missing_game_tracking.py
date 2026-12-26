
import pandas as pd
from pathlib import Path

TARGET_GAME = "2023100108"

FILES = [
    "game_tracking_2023.csv",
    "game_tracking_2024.csv",
    "game_tracking_2025.csv",
]

for filename in FILES:
    path = Path(filename)

    if not path.exists():
        print(f"\n{filename}: FILE NOT FOUND")
        continue

    found = False
    row_count = 0

    for chunk in pd.read_csv(
        path,
        usecols=["game_id"],
        dtype={"game_id": "string"},
        chunksize=250_000
    ):
        mask = chunk["game_id"].str.strip().eq(TARGET_GAME)
        count = int(mask.sum())

        if count:
            found = True
            row_count += count

    print(
        f"{filename}: "
        f"{'FOUND' if found else 'NOT FOUND'} "
        f"({row_count:,} matching tracking rows)"
    )
