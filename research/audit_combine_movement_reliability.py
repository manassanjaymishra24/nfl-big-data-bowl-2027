
import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "combine_tracking.csv"

OUTPUT_DIR = BASE_DIR / "combine_movement_reliability"
OUTPUT_DIR.mkdir(exist_ok=True)

GROUP_COLUMNS = [
    "nfl_id",
    "event_id",
    "drill_type",
    "drill_name",
    "attempt",
]

# Diagnostic values only; no threshold is selected automatically.
MOVEMENT_THRESHOLDS = [0.001, 0.01, 0.05, 0.1, 0.25, 0.5]


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading combine tracking data...")

df = pd.read_csv(INPUT_FILE)

df = df[df["entity_type"] == "PLAYER"].copy()

df["time"] = pd.to_datetime(df["time"], errors="coerce")

df = df.sort_values(
    GROUP_COLUMNS + ["time"]
).reset_index(drop=True)

print("Player observations:", len(df))


# ============================================================
# 1. COORDINATE MOVEMENT AND RECORDED DISTANCE
# ============================================================

print("\nCalculating coordinate-derived movement...")

grouped = df.groupby(GROUP_COLUMNS, sort=False)

df["previous_x"] = grouped["x"].shift(1)
df["previous_y"] = grouped["y"].shift(1)
df["previous_time"] = grouped["time"].shift(1)

df["dx"] = df["x"] - df["previous_x"]
df["dy"] = df["y"] - df["previous_y"]

df["coordinate_step_distance"] = np.sqrt(
    df["dx"] ** 2 + df["dy"] ** 2
)

df["time_gap_seconds"] = (
    df["time"] - df["previous_time"]
).dt.total_seconds()

# First observation in each sequence has no previous step.
first_observation = df["previous_time"].isna()

df.loc[
    first_observation,
    "coordinate_step_distance"
] = np.nan


# ============================================================
# 2. TIME GAP ANALYSIS
# ============================================================

print("\nInspecting timestamp intervals...")

valid_gaps = df["time_gap_seconds"].dropna()

gap_summary = pd.DataFrame([{
    "interval_count": len(valid_gaps),
    "mean_interval": valid_gaps.mean(),
    "median_interval": valid_gaps.median(),
    "min_interval": valid_gaps.min(),
    "max_interval": valid_gaps.max(),
    "intervals_over_0_1_seconds": (
        valid_gaps > 0.1
    ).sum(),
    "intervals_over_0_2_seconds": (
        valid_gaps > 0.2
    ).sum(),
    "intervals_over_0_5_seconds": (
        valid_gaps > 0.5
    ).sum(),
}])

gap_summary.to_csv(
    OUTPUT_DIR / "timestamp_gap_summary.csv",
    index=False,
)

gap_distribution = (
    df.groupby(GROUP_COLUMNS, sort=False)
    .agg(
        observation_count=("time", "size"),
        median_interval=("time_gap_seconds", "median"),
        maximum_interval=("time_gap_seconds", "max"),
        intervals_over_0_1=(
            "time_gap_seconds",
            lambda x: (x > 0.1).sum()
        ),
        intervals_over_0_2=(
            "time_gap_seconds",
            lambda x: (x > 0.2).sum()
        ),
    )
    .reset_index()
)

gap_distribution.to_csv(
    OUTPUT_DIR / "sequence_timestamp_gaps.csv",
    index=False,
)

print("\nTimestamp gap summary:")
print(gap_summary.round(4).to_string(index=False))


# ============================================================
# 3. COMPARE DIS WITH COORDINATE STEP DISTANCE
# ============================================================

print("\nComparing recorded dis with coordinate movement...")

distance_data = df.dropna(
    subset=["coordinate_step_distance", "dis"]
).copy()

distance_data = distance_data[
    distance_data["coordinate_step_distance"] > 0
]

overall_correlation = distance_data[
    ["coordinate_step_distance", "dis"]
].corr(method="spearman").iloc[0, 1]

overall_pearson = distance_data[
    ["coordinate_step_distance", "dis"]
].corr(method="pearson").iloc[0, 1]

print("Overall Spearman correlation:", overall_correlation)
print("Overall Pearson correlation:", overall_pearson)

distance_data["distance_ratio"] = (
    distance_data["coordinate_step_distance"]
    / distance_data["dis"].replace(0, np.nan)
)

distance_data["distance_difference"] = (
    distance_data["coordinate_step_distance"]
    - distance_data["dis"]
)

overall_distance_summary = pd.DataFrame([{
    "observation_count": len(distance_data),
    "spearman_correlation": overall_correlation,
    "pearson_correlation": overall_pearson,
    "median_coordinate_distance": (
        distance_data["coordinate_step_distance"].median()
    ),
    "median_recorded_dis": distance_data["dis"].median(),
    "median_distance_ratio": (
        distance_data["distance_ratio"].median()
    ),
    "ratio_p25": (
        distance_data["distance_ratio"].quantile(0.25)
    ),
    "ratio_p75": (
        distance_data["distance_ratio"].quantile(0.75)
    ),
}])

overall_distance_summary.to_csv(
    OUTPUT_DIR / "overall_distance_comparison.csv",
    index=False,
)

# Compare each drill independently.
drill_distance_rows = []

for keys, group in distance_data.groupby(
    ["drill_type", "drill_name"],
    dropna=False,
):

    correlation = group[
        ["coordinate_step_distance", "dis"]
    ].corr(method="spearman").iloc[0, 1]

    drill_distance_rows.append({
        "drill_type": keys[0],
        "drill_name": keys[1],
        "observation_count": len(group),
        "spearman_correlation": correlation,
        "median_coordinate_step": (
            group["coordinate_step_distance"].median()
        ),
        "median_recorded_dis": group["dis"].median(),
        "median_distance_ratio": (
            group["distance_ratio"].median()
        ),
        "ratio_p25": group["distance_ratio"].quantile(0.25),
        "ratio_p75": group["distance_ratio"].quantile(0.75),
        "median_distance_difference": (
            group["distance_difference"].median()
        ),
    })

drill_distance = pd.DataFrame(drill_distance_rows)

drill_distance.to_csv(
    OUTPUT_DIR / "drill_distance_relationship.csv",
    index=False,
)

print("\nOverall distance comparison:")
print(overall_distance_summary.round(4).to_string(index=False))


# ============================================================
# 4. CALCULATE VALID MOVEMENT HEADINGS
# ============================================================

print("\nCalculating movement headings...")

df["movement_heading"] = np.degrees(
    np.arctan2(df["dy"], df["dx"])
)

df["movement_heading"] = (
    df["movement_heading"] + 360
) % 360

# The first step in a sequence is undefined.
df.loc[first_observation, "movement_heading"] = np.nan

# A movement heading is undefined for a zero-distance step.
df.loc[
    df["coordinate_step_distance"] == 0,
    "movement_heading"
] = np.nan

# Shift heading and movement distance by one observation.
df["previous_movement_heading"] = (
    df.groupby(GROUP_COLUMNS, sort=False)[
        "movement_heading"
    ].shift(1)
)

df["previous_step_distance"] = (
    df.groupby(GROUP_COLUMNS, sort=False)[
        "coordinate_step_distance"
    ].shift(1)
)

# Circular angle difference.
angle_difference = (
    df["movement_heading"]
    - df["previous_movement_heading"]
)

df["raw_heading_change"] = (
    (angle_difference + 180) % 360
) - 180

df["raw_heading_change"] = (
    df["raw_heading_change"].abs()
)

# A valid heading change requires two consecutive valid steps.
df["valid_consecutive_steps"] = (
    df["coordinate_step_distance"].notna()
    & df["previous_step_distance"].notna()
    & df["movement_heading"].notna()
    & df["previous_movement_heading"].notna()
    & (df["time_gap_seconds"] > 0)
)

df.loc[
    ~df["valid_consecutive_steps"],
    "raw_heading_change"
] = np.nan


# ============================================================
# 5. THRESHOLD SENSITIVITY
# ============================================================

print("\nTesting heading-change sensitivity...")

threshold_rows = []

for threshold in MOVEMENT_THRESHOLDS:

    # Both the previous and current movement steps must
    # independently meet the diagnostic threshold.
    valid = (
        df["valid_consecutive_steps"]
        & (
            df["coordinate_step_distance"]
            >= threshold
        )
        & (
            df["previous_step_distance"]
            >= threshold
        )
    )

    selected = df.loc[valid, "raw_heading_change"].dropna()

    threshold_rows.append({
        "minimum_step_distance": threshold,
        "valid_heading_changes": len(selected),
        "percentage_of_all_observations": (
            len(selected) / len(df) * 100
        ),
        "mean_heading_change": (
            selected.mean() if len(selected) else np.nan
        ),
        "median_heading_change": (
            selected.median() if len(selected) else np.nan
        ),
        "p90_heading_change": (
            selected.quantile(0.90)
            if len(selected) else np.nan
        ),
        "p95_heading_change": (
            selected.quantile(0.95)
            if len(selected) else np.nan
        ),
    })

threshold_results = pd.DataFrame(threshold_rows)

threshold_results.to_csv(
    OUTPUT_DIR / "valid_heading_threshold_sensitivity.csv",
    index=False,
)

print("\nHeading threshold sensitivity:")
print(threshold_results.round(3).to_string(index=False))


# ============================================================
# 6. SEQUENCE-LEVEL VALID HEADING METRICS
# ============================================================

print("\nBuilding sequence-level heading metrics...")

sequence_rows = []

for keys, group in df.groupby(GROUP_COLUMNS, sort=False):

    row = {
        "nfl_id": keys[0],
        "event_id": keys[1],
        "drill_type": keys[2],
        "drill_name": keys[3],
        "attempt": keys[4],
        "observation_count": len(group),
    }

    for threshold in MOVEMENT_THRESHOLDS:

        valid = (
            group["valid_consecutive_steps"]
            & (
                group["coordinate_step_distance"]
                >= threshold
            )
            & (
                group["previous_step_distance"]
                >= threshold
            )
        )

        changes = group.loc[
            valid, "raw_heading_change"
        ].dropna()

        suffix = str(threshold).replace(".", "_")

        row[f"heading_count_{suffix}"] = len(changes)

        row[f"mean_heading_{suffix}"] = (
            changes.mean() if len(changes) else np.nan
        )

        row[f"median_heading_{suffix}"] = (
            changes.median() if len(changes) else np.nan
        )

        row[f"total_heading_{suffix}"] = (
            changes.sum() if len(changes) else np.nan
        )

    sequence_rows.append(row)

sequence_metrics = pd.DataFrame(sequence_rows)

sequence_metrics.to_csv(
    OUTPUT_DIR / "valid_sequence_heading_metrics.csv",
    index=False,
)


# ============================================================
# 7. SAVE OBSERVATION-LEVEL DIAGNOSTICS
# ============================================================

observation_columns = GROUP_COLUMNS + [
    "time",
    "x",
    "y",
    "s",
    "a",
    "dis",
    "dx",
    "dy",
    "coordinate_step_distance",
    "time_gap_seconds",
    "movement_heading",
    "previous_movement_heading",
    "previous_step_distance",
    "raw_heading_change",
    "valid_consecutive_steps",
]

df[observation_columns].to_csv(
    OUTPUT_DIR / "observation_movement_diagnostics.csv",
    index=False,
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("MOVEMENT RELIABILITY AUDIT COMPLETE")
print("=" * 65)

print("Player observations:", len(df))
print("Sequences:", len(sequence_metrics))

print(
    "Valid consecutive heading changes:",
    df["raw_heading_change"].notna().sum()
)

print(
    "Zero-distance coordinate steps:",
    (df["coordinate_step_distance"] == 0).sum()
)

print(
    "Timestamp intervals above 0.2 seconds:",
    (df["time_gap_seconds"] > 0.2).sum()
)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nRaw data preserved. No observations removed.")
