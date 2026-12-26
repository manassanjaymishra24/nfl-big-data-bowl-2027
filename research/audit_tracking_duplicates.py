
import pandas as pd
from pathlib import Path

FILES = [
    "game_tracking_2023.csv",
    "game_tracking_2024.csv",
    "game_tracking_2025.csv",
]

KEYS = ["game_id", "play_id", "nfl_id", "time"]

for filename in FILES:
    path = Path(filename)

    if not path.exists():
        print(f"\nFile not found: {filename}")
        continue

    print(f"\nChecking duplicates: {filename}")

    total_rows = 0
    duplicate_rows = 0
    duplicate_keys = 0

    # Retain only keys, not the entire tracking data.
    seen = set()

    for chunk in pd.read_csv(
        path,
        usecols=KEYS,
        dtype={col: "string" for col in KEYS},
        chunksize=500_000,
    ):
        total_rows += len(chunk)

        counts = chunk.groupby(KEYS, dropna=False).size()
        duplicate_rows += int((counts[counts > 1] - 1).sum())
        duplicate_keys += int((counts > 1).sum())

        # Check duplicates that may cross chunk boundaries.
        for row in chunk.itertuples(index=False, name=None):
            if row in seen:
                duplicate_rows += 1
            else:
                seen.add(row)

        if total_rows % 2_000_000 == 0:
            print(f"  Processed {total_rows:,} rows...")

    print(f"Total rows: {total_rows:,}")
    print(f"Duplicate keys within chunks: {duplicate_keys:,}")
    print(f"Duplicate rows found: {duplicate_rows:,}")
    print(f"Unique keys retained: {len(seen):,}")
