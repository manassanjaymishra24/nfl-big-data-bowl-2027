
import csv
import json
from pathlib import Path
from collections import Counter

FILES = [
    "game_tracking_2023.csv",
    "game_tracking_2024.csv",
    "game_tracking_2025.csv",
]

for filename in FILES:
    path = Path(filename)

    if not path.exists():
        print(f"\nSKIPPED: {filename} — file not found")
        continue

    print(f"\n{'=' * 55}")
    print(f"FILE: {filename}")
    print(f"SIZE: {path.stat().st_size / (1024**2):.1f} MB")

    row_count = 0
    malformed_rows = 0
    missing = Counter()
    unique_games = set()
    unique_players = set()
    unique_game_plays = set()
    min_max = {}
    columns = None

    numeric_columns = ["x", "y", "s", "a", "dis", "o", "dir"]

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames

        for row in reader:
            row_count += 1

            if None in row:
                malformed_rows += 1

            for col in columns:
                value = row.get(col)
                if value is None or value.strip() in ("", "NA", "NaN", "null"):
                    missing[col] += 1

            if row.get("game_id"):
                unique_games.add(row["game_id"])

            if row.get("nfl_id"):
                unique_players.add(row["nfl_id"])

            if row.get("game_id") and row.get("play_id"):
                unique_game_plays.add(
                    (row["game_id"], row["play_id"])
                )

            for col in numeric_columns:
                try:
                    value = float(row[col])
                except (ValueError, TypeError, KeyError):
                    continue

                if col not in min_max:
                    min_max[col] = [value, value]
                else:
                    min_max[col][0] = min(min_max[col][0], value)
                    min_max[col][1] = max(min_max[col][1], value)

    report = {
        "file": filename,
        "columns": columns,
        "data_rows": row_count,
        "malformed_rows_with_extra_columns": malformed_rows,
        "unique_games": len(unique_games),
        "unique_players": len(unique_players),
        "unique_game_play_pairs": len(unique_game_plays),
        "missing_counts": dict(missing),
        "numeric_min_max": min_max,
    }

    output = path.with_suffix(".audit.json")
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Report saved to: {output}")
