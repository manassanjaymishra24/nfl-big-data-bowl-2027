
import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "combine_tracking.csv"

OUTPUT_DIR = BASE_DIR / "combine_tracking_refinement"
OUTPUT_DIR.mkdir(exist_ok=True)

SHORT_SEQUENCES = [
    {
        "nfl_id": 57337,
        "event_id": "20240303101000_1709502890626_000",
        "attempt": 1,
    },
    {
        "nfl_id": 57347,
        "event_id": "20240301100300_1709331900370_000",
        "attempt": 2,
    },
    {
        "nfl_id": 58424,
        "event_id": "20250228100500_1740793859122_000",
        "attempt": 2,
    },
]

# Diagnostic movement-distance levels, in coordinate units.
# These are sensitivity-analysis values, NOT selected cutoffs.
MOVEMENT_LEVELS = [0.001, 0.01, 0.05, 0.1, 0.25, 0.5]


# ============================================================
# LOAD AND PREPARE DATA
# ============================================================

print("\nLoading combine tracking data...")

df = pd.read_csv(INPUT_FILE)

print("Raw rows:", len(df))

# Only player observations
df = df[df["entity_type"] == "PLAYER"].copy()

df["time"] = pd.to_datetime(df["time"], errors="coerce")

GROUP_COLUMNS = [
    "nfl_id",
    "event_id",
    "drill_type",
    "drill_name",
    "attempt",
]

df = df.sort_values(GROUP_COLUMNS + ["time"]).reset_index(drop=True)

print("Player observations:", len(df))


# ============================================================
# 1. CONSECUTIVE MOVEMENT CALCULATIONS
# ============================================================

print("\nCalculating consecutive movement...")

grouped = df.groupby(GROUP_COLUMNS, sort=False)

df["previous_x"] = grouped["x"].shift(1)
df["previous_y"] = grouped["y"].shift(1)

df["dx"] = df["x"] - df["previous_x"]
df["dy"] = df["y"] - df["previous_y"]

df["coordinate_step_distance"] = np.sqrt(
    df["dx"] ** 2 + df["dy"] ** 2
)

# Direction of each coordinate movement
df["movement_heading"] = np.degrees(
    np.arctan2(df["dy"], df["dx"])
)

# Normalize heading into 0–360 degrees
df["movement_heading"] = (
    df["movement_heading"] + 360
) % 360

df["previous_heading"] = grouped["movement_heading"].shift(1)

# Circular angular difference, always between 0 and 180 degrees
raw_angle_difference = (
    df["movement_heading"] - df["previous_heading"]
)

df["coordinate_heading_change"] = (
    (raw_angle_difference + 180) % 360
) - 180

df["coordinate_heading_change"] = (
    df["coordinate_heading_change"].abs()
)

# First movement in a sequence has no preceding movement
df.loc[
    df["previous_x"].isna(),
    "coordinate_heading_change"
] = np.nan


# ============================================================
# 2. SEQUENCE-LEVEL DIAGNOSTICS
# ============================================================

print("\nBuilding sequence-level diagnostics...")

sequence_rows = []

for keys, group in df.groupby(GROUP_COLUMNS, sort=False):

    group = group.sort_values("time")

    coordinate_distances = group[
        "coordinate_step_distance"
    ].dropna()

    heading_changes = group[
        "coordinate_heading_change"
    ].dropna()

    recorded_distances = group["dis"].dropna()

    duration = (
        group["time"].max() - group["time"].min()
    ).total_seconds()

    coordinate_path = coordinate_distances.sum()

    recorded_dis_sum = recorded_distances.sum()

    sequence_rows.append({
        "nfl_id": keys[0],
        "event_id": keys[1],
        "drill_type": keys[2],
        "drill_name": keys[3],
        "attempt": keys[4],

        "observation_count": len(group),
        "duration_seconds": duration,

        "coordinate_path_length": coordinate_path,
        "recorded_dis_sum": recorded_dis_sum,

        "distance_difference": (
            coordinate_path - recorded_dis_sum
        ),

        "coordinate_to_recorded_distance_ratio": (
            coordinate_path / recorded_dis_sum
            if recorded_dis_sum > 0 else np.nan
        ),

        "mean_coordinate_step": (
            coordinate_distances.mean()
            if len(coordinate_distances) else np.nan
        ),

        "median_coordinate_step": (
            coordinate_distances.median()
            if len(coordinate_distances) else np.nan
        ),

        "mean_heading_change": (
            heading_changes.mean()
            if len(heading_changes) else np.nan
        ),

        "median_heading_change": (
            heading_changes.median()
            if len(heading_changes) else np.nan
        ),

        "total_heading_change": (
            heading_changes.sum()
            if len(heading_changes) else np.nan
        ),

        "heading_change_observations": len(heading_changes),
    })


sequence_df = pd.DataFrame(sequence_rows)

sequence_file = (
    OUTPUT_DIR / "sequence_movement_diagnostics.csv"
)

sequence_df.to_csv(sequence_file, index=False)

print("Saved:", sequence_file)


# ============================================================
# 3. HEADING CHANGE VS SEQUENCE LENGTH
# ============================================================

print("\nInvestigating heading changes vs sequence length...")

correlation_columns = [
    "observation_count",
    "duration_seconds",
    "coordinate_path_length",
    "mean_coordinate_step",
    "mean_heading_change",
    "median_heading_change",
    "total_heading_change",
]

correlation = sequence_df[
    correlation_columns
].corr(method="spearman")

correlation_file = (
    OUTPUT_DIR / "heading_length_correlations.csv"
)

correlation.to_csv(correlation_file)

print("\nSpearman correlations:")
print(correlation.round(3))

print("\nSaved:", correlation_file)


# ============================================================
# 4. SMALL-MOVEMENT HEADING ANALYSIS
# ============================================================

print("\nInvestigating heading changes during small movements...")

movement_rows = []

valid_movements = df.dropna(
    subset=[
        "coordinate_step_distance",
        "coordinate_heading_change",
    ]
).copy()

for threshold in MOVEMENT_LEVELS:

    selected = valid_movements[
        valid_movements["coordinate_step_distance"] >= threshold
    ]

    movement_rows.append({
        "minimum_step_distance": threshold,
        "movement_observations": len(selected),
        "percentage_of_valid_observations": (
            len(selected) / len(valid_movements) * 100
            if len(valid_movements) else np.nan
        ),
        "mean_heading_change": (
            selected["coordinate_heading_change"].mean()
            if len(selected) else np.nan
        ),
        "median_heading_change": (
            selected["coordinate_heading_change"].median()
            if len(selected) else np.nan
        ),
        "p90_heading_change": (
            selected["coordinate_heading_change"].quantile(0.90)
            if len(selected) else np.nan
        ),
    })

movement_sensitivity = pd.DataFrame(movement_rows)

movement_file = (
    OUTPUT_DIR / "small_movement_heading_sensitivity.csv"
)

movement_sensitivity.to_csv(movement_file, index=False)

print("\nSmall-movement sensitivity:")
print(movement_sensitivity.round(3).to_string(index=False))

print("\nSaved:", movement_file)


# ============================================================
# 5. INSPECT THE THREE SHORT SEQUENCES
# ============================================================

print("\nInspecting previously flagged short sequences...")

short_sequence_frames = []

for item in SHORT_SEQUENCES:

    mask = (
        (df["nfl_id"] == item["nfl_id"])
        & (df["event_id"] == item["event_id"])
        & (df["attempt"] == item["attempt"])
    )

    selected = df[mask].copy()

    if selected.empty:
        print(
            "WARNING: Sequence not found:",
            item["nfl_id"],
            item["event_id"],
        )
        continue

    selected = selected.sort_values("time")

    selected["sequence_observation_number"] = range(
        1, len(selected) + 1
    )

    short_sequence_frames.append(selected)

    print(
        f"\nPlayer: {item['nfl_id']} | "
        f"Drill: {selected['drill_name'].iloc[0]} | "
        f"Observations: {len(selected)}"
    )

    print(
        selected[
            [
                "sequence_observation_number",
                "time",
                "x",
                "y",
                "s",
                "a",
                "dis",
                "coordinate_step_distance",
                "coordinate_heading_change",
            ]
        ].round(4).to_string(index=False)
    )


if short_sequence_frames:

    short_df = pd.concat(
        short_sequence_frames,
        ignore_index=True,
    )

    short_file = (
        OUTPUT_DIR / "short_sequence_coordinate_inspection.csv"
    )

    short_df.to_csv(short_file, index=False)

    print("\nSaved:", short_file)


# ============================================================
# 6. DISTANCE COMPARISON BY DRILL
# ============================================================

print("\nComparing coordinate and recorded distance by drill...")

drill_comparison = (
    sequence_df.groupby(
        ["drill_type", "drill_name"],
        dropna=False,
    )
    .agg(
        sequence_count=("nfl_id", "size"),
        median_coordinate_path=(
            "coordinate_path_length", "median"
        ),
        median_recorded_dis=(
            "recorded_dis_sum", "median"
        ),
        median_distance_ratio=(
            "coordinate_to_recorded_distance_ratio",
            "median",
        ),
        median_distance_difference=(
            "distance_difference", "median"
        ),
    )
    .reset_index()
)

drill_file = (
    OUTPUT_DIR / "drill_distance_comparison.csv"
)

drill_comparison.to_csv(drill_file, index=False)

print("Saved:", drill_file)


# ============================================================
# 7. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("COMBINE TRACKING REFINEMENT DIAGNOSTICS COMPLETE")
print("=" * 60)

print("Total sequences:", len(sequence_df))

print(
    "Sequences with zero coordinate distance:",
    (sequence_df["coordinate_path_length"] == 0).sum()
)

print(
    "Sequences with missing recorded distance:",
    sequence_df["recorded_dis_sum"].isna().sum()
)

print(
    "Median coordinate-to-recorded distance ratio:",
    sequence_df[
        "coordinate_to_recorded_distance_ratio"
    ].median()
)

print("\nOutput directory:", OUTPUT_DIR)
print("All raw observations preserved.")
