
import pandas as pd
import json
from pathlib import Path

FILES = [
    "game_tracking_2023.csv",
    "game_tracking_2024.csv",
    "game_tracking_2025.csv",
]

NUMERIC_COLUMNS = ["x", "y", "s", "a", "dis", "o", "dir"]
CHUNK_SIZE = 200_000

for filename in FILES:
    path = Path(filename)

    if not path.exists():
        print(f"\nFile not found: {filename}")
        continue

    print(f"\n{'=' * 60}")
    print(f"Auditing measurements: {filename}")

    total_rows = 0
    missing = {col: 0 for col in NUMERIC_COLUMNS}
    non_numeric = {col: 0 for col in NUMERIC_COLUMNS}
    out_of_field_x = 0
    out_of_field_y = 0
    negative_speed = 0
    negative_distance = 0
    negative_acceleration = 0
    invalid_angles = {col: 0 for col in ["o", "dir"]}
    extrema = {
        col: {"min": float("inf"), "max": float("-inf")}
        for col in NUMERIC_COLUMNS
    }

    for chunk in pd.read_csv(
        path,
        usecols=NUMERIC_COLUMNS,
        chunksize=CHUNK_SIZE,
    ):
        total_rows += len(chunk)

        for col in NUMERIC_COLUMNS:
            original = chunk[col]
            numeric = pd.to_numeric(original, errors="coerce")

            missing[col] += int(original.isna().sum())
            non_numeric[col] += int(
                (original.notna() & numeric.isna()).sum()
            )

            valid = numeric.dropna()
            if not valid.empty:
                extrema[col]["min"] = min(
                    extrema[col]["min"], float(valid.min())
                )
                extrema[col]["max"] = max(
                    extrema[col]["max"], float(valid.max())
                )

        x = pd.to_numeric(chunk["x"], errors="coerce")
        y = pd.to_numeric(chunk["y"], errors="coerce")
        s = pd.to_numeric(chunk["s"], errors="coerce")
        a = pd.to_numeric(chunk["a"], errors="coerce")
        dis = pd.to_numeric(chunk["dis"], errors="coerce")
        o = pd.to_numeric(chunk["o"], errors="coerce")
        direction = pd.to_numeric(chunk["dir"], errors="coerce")

        # Nominal field bounds; these are flags, not deletion rules.
        out_of_field_x += int(((x < 0) | (x > 120)).sum())
        out_of_field_y += int(((y < 0) | (y > 53.3)).sum())

        negative_speed += int((s < 0).sum())
        negative_distance += int((dis < 0).sum())
        negative_acceleration += int((a < 0).sum())

        for col, values in [("o", o), ("dir", direction)]:
            invalid_angles[col] += int(
                ((values < 0) | (values > 360)).sum()
            )

        if total_rows % 1_000_000 < CHUNK_SIZE:
            print(f"  Processed {total_rows:,} rows...")

    for col in extrema:
        if extrema[col]["min"] == float("inf"):
            extrema[col] = None

    report = {
        "file": filename,
        "total_rows": total_rows,
        "missing_numeric_values": missing,
        "non_numeric_values": non_numeric,
        "numeric_min_max": extrema,
        "x_outside_0_to_120": out_of_field_x,
        "y_outside_0_to_53_3": out_of_field_y,
        "negative_speed": negative_speed,
        "negative_distance": negative_distance,
        "negative_acceleration": negative_acceleration,
        "angles_outside_0_to_360": invalid_angles,
    }

    output = path.with_suffix(".measurements.json")
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"Report saved: {output}")
