
import pandas as pd
from pathlib import Path

FILES = [
    "game_tracking_2023.csv",
    "game_tracking_2024.csv",
    "game_tracking_2025.csv",
]

for filename in FILES:
    path = Path(filename)
    if not path.exists():
        continue

    print(f"\n{'=' * 65}")
    print(filename)

    largest_distance = []
    largest_acceleration = []
    negative_acceleration = []
    outside_field = []

    for chunk in pd.read_csv(
        path,
        chunksize=200_000,
    ):
        largest_distance.append(
            chunk.nlargest(5, "dis")
        )

        largest_acceleration.append(
            chunk.nlargest(5, "a")
        )

        negative = chunk[chunk["a"] < 0]
        if not negative.empty:
            negative_acceleration.append(negative)

        outside = chunk[
            (chunk["x"] < 0) | (chunk["x"] > 120)
            | (chunk["y"] < 0) | (chunk["y"] > 53.3)
        ]
        if not outside.empty:
            outside_field.append(outside.head(5))

    distance_top = (
        pd.concat(largest_distance)
        .nlargest(10, "dis")
    )

    acceleration_top = (
        pd.concat(largest_acceleration)
        .nlargest(10, "a")
    )

    print("\nLargest distance values:")
    print(distance_top.to_string(index=False))

    print("\nLargest acceleration values:")
    print(acceleration_top.to_string(index=False))

    if negative_acceleration:
        print("\nNegative acceleration examples:")
        print(
            pd.concat(negative_acceleration)
            .head(10)
            .to_string(index=False)
        )

    if outside_field:
        print("\nExamples outside nominal field bounds:")
        print(
            pd.concat(outside_field)
            .head(10)
            .to_string(index=False)
        )

    output = path.with_suffix(".outlier_examples.csv")

    examples = pd.concat(
        [distance_top, acceleration_top],
        ignore_index=True,
    ).drop_duplicates()

    examples.to_csv(output, index=False)
    print(f"\nExtreme-value examples saved to {output}")
