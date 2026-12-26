
import pandas as pd
import numpy as np

# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

BASE = r"C:\Users\Lenovo\Desktop\nfl-big-data-bowl-2027\nfl-big-data-bowl-2027"

FEATURE_FILE = BASE + r"\combine_tracking_attempt_features.csv"

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading combine tracking features...")

df = pd.read_csv(FEATURE_FILE, low_memory=False)

print("Total sequences:", len(df))
print("Unique players:", df["nfl_id"].nunique())

# --------------------------------------------------
# REQUIRED COLUMNS
# --------------------------------------------------

required_columns = [
    "nfl_id",
    "event_id",
    "drill_type",
    "drill_name",
    "attempt",
    "combine_position",
    "observation_count",
    "duration_seconds",
    "speed_mean",
    "speed_max",
    "acceleration_mean",
    "acceleration_max",
    "acceleration_min",
    "coordinate_path_length",
    "net_displacement",
    "movement_efficiency",
    "total_heading_change",
    "mean_heading_change",
    "recorded_dis_mean"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing expected columns: {missing_columns}"
    )

# --------------------------------------------------
# BASIC VALIDATION
# --------------------------------------------------

print("\nBASIC VALIDATION")

print("Missing values in important features:")

print(
    df[required_columns]
    .isna()
    .sum()
    .to_string()
)

print("\nDuplicate sequence keys:")

sequence_keys = [
    "nfl_id",
    "event_id",
    "drill_type",
    "drill_name",
    "attempt"
]

print(df.duplicated(sequence_keys).sum())

# --------------------------------------------------
# DRILL DISTRIBUTION
# --------------------------------------------------

print("\nDRILL DISTRIBUTION")

drill_distribution = (
    df.groupby(
        ["drill_type", "drill_name"],
        dropna=False
    )
    .agg(
        sequence_count=("nfl_id", "size"),
        unique_players=("nfl_id", "nunique"),
        total_observations=("observation_count", "sum"),
        median_duration=("duration_seconds", "median"),
        median_speed=("speed_mean", "median"),
        median_max_speed=("speed_max", "median")
    )
    .reset_index()
    .sort_values("sequence_count", ascending=False)
)

print(drill_distribution.to_string(index=False))

# --------------------------------------------------
# POSITION AND DRILL COMPARISON
# --------------------------------------------------

print("\nPOSITION AND DRILL FEATURE DISTRIBUTIONS")

position_drill = (
    df.groupby(
        ["combine_position", "drill_type", "drill_name"],
        dropna=False
    )
    .agg(
        sequence_count=("nfl_id", "size"),
        unique_players=("nfl_id", "nunique"),
        median_duration=("duration_seconds", "median"),
        mean_speed=("speed_mean", "mean"),
        median_speed=("speed_mean", "median"),
        p90_speed=("speed_mean", lambda x: x.quantile(0.90)),
        median_max_speed=("speed_max", "median"),
        median_acceleration=("acceleration_mean", "median"),
        p90_acceleration=("acceleration_mean", lambda x: x.quantile(0.90)),
        median_efficiency=("movement_efficiency", "median"),
        p10_efficiency=("movement_efficiency", lambda x: x.quantile(0.10)),
        p90_efficiency=("movement_efficiency", lambda x: x.quantile(0.90)),
        median_heading_change=("total_heading_change", "median"),
        p90_heading_change=("total_heading_change", lambda x: x.quantile(0.90))
    )
    .reset_index()
)

print("Position-drill combinations:", len(position_drill))

# --------------------------------------------------
# FEATURE DISTRIBUTIONS
# --------------------------------------------------

distribution_fields = [
    "observation_count",
    "duration_seconds",
    "speed_mean",
    "speed_max",
    "acceleration_mean",
    "acceleration_max",
    "acceleration_min",
    "coordinate_path_length",
    "net_displacement",
    "movement_efficiency",
    "total_heading_change",
    "mean_heading_change",
    "recorded_dis_mean"
]

print("\nOVERALL FEATURE DISTRIBUTIONS")

distribution_summary = (
    df[distribution_fields]
    .describe(
        percentiles=[0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    )
    .T
)

print(distribution_summary.to_string())

# --------------------------------------------------
# SHORT SEQUENCES
# --------------------------------------------------

print("\nSHORTEST SEQUENCES")

short_sequences = (
    df.sort_values(
        ["observation_count", "duration_seconds"]
    )
    .head(30)
)

print(
    short_sequences[
        [
            "nfl_id",
            "event_id",
            "drill_type",
            "drill_name",
            "attempt",
            "observation_count",
            "duration_seconds",
            "speed_max"
        ]
    ].to_string(index=False)
)

# --------------------------------------------------
# EXTREME MOVEMENT OBSERVATIONS
# --------------------------------------------------

print("\nHIGHEST RECORDED MAXIMUM SPEED")

print(
    df.nlargest(15, "speed_max")[
        [
            "nfl_id",
            "event_id",
            "drill_name",
            "attempt",
            "combine_position",
            "observation_count",
            "speed_max",
            "acceleration_max"
        ]
    ].to_string(index=False)
)

print("\nHIGHEST RECORDED MAXIMUM ACCELERATION")

print(
    df.nlargest(15, "acceleration_max")[
        [
            "nfl_id",
            "event_id",
            "drill_name",
            "attempt",
            "combine_position",
            "observation_count",
            "acceleration_max",
            "speed_max"
        ]
    ].to_string(index=False)
)

print("\nHIGHEST TOTAL HEADING CHANGE")

print(
    df.nlargest(15, "total_heading_change")[
        [
            "nfl_id",
            "event_id",
            "drill_name",
            "attempt",
            "combine_position",
            "observation_count",
            "duration_seconds",
            "total_heading_change"
        ]
    ].to_string(index=False)
)

# --------------------------------------------------
# MOVEMENT EFFICIENCY DISTRIBUTION
# --------------------------------------------------

print("\nMOVEMENT EFFICIENCY BY DRILL")

efficiency_summary = (
    df.groupby(
        ["drill_type", "drill_name"],
        dropna=False
    )["movement_efficiency"]
    .agg(
        ["count", "mean", "median", "min", "max"]
    )
    .reset_index()
)

print(efficiency_summary.to_string(index=False))

# --------------------------------------------------
# SAVE INSPECTION OUTPUTS
# --------------------------------------------------

drill_distribution.to_csv(
    BASE + r"\combine_tracking_drill_distribution.csv",
    index=False
)

position_drill.to_csv(
    BASE + r"\combine_tracking_position_drill_inspection.csv",
    index=False
)

distribution_summary.to_csv(
    BASE + r"\combine_tracking_feature_distributions.csv"
)

short_sequences.to_csv(
    BASE + r"\combine_tracking_short_sequences.csv",
    index=False
)

efficiency_summary.to_csv(
    BASE + r"\combine_tracking_efficiency_summary.csv",
    index=False
)

print("\nInspection files generated:")

print("1. combine_tracking_drill_distribution.csv")
print("2. combine_tracking_position_drill_inspection.csv")
print("3. combine_tracking_feature_distributions.csv")
print("4. combine_tracking_short_sequences.csv")
print("5. combine_tracking_efficiency_summary.csv")

print("\nCombine tracking feature inspection complete.")
