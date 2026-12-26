
import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

TRACKING_FILE = BASE_DIR / "combine_tracking.csv"
RESULTS_FILE = BASE_DIR / "combine_results.csv"
PLAYERS_FILE = BASE_DIR / "players.csv"

OUTPUT_DIR = BASE_DIR / "final_combine_movement"
OUTPUT_DIR.mkdir(exist_ok=True)

GROUP_COLUMNS = [
    "nfl_id", "event_id", "drill_type",
    "drill_name", "attempt"
]

HEADING_THRESHOLDS = [0.05, 0.10, 0.25]


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading data...")

tracking = pd.read_csv(TRACKING_FILE)
results = pd.read_csv(RESULTS_FILE)
players = pd.read_csv(PLAYERS_FILE)

tracking = tracking[
    tracking["entity_type"] == "PLAYER"
].copy()

tracking["time"] = pd.to_datetime(
    tracking["time"], errors="coerce"
)

print("Player observations:", len(tracking))


# ============================================================
# METADATA MERGE
# ============================================================

print("\nMerging metadata...")

# draft_year already exists in tracking.
metadata = results[
    ["nfl_id", "combine_position"]
].drop_duplicates("nfl_id")

roster_metadata = players[
    ["nfl_id", "nfl_position"]
].drop_duplicates("nfl_id")

tracking = tracking.merge(
    metadata,
    on="nfl_id",
    how="left",
    validate="many_to_one"
)

tracking = tracking.merge(
    roster_metadata,
    on="nfl_id",
    how="left",
    validate="many_to_one"
)

# Verify draft years.
year_check = tracking[
    ["nfl_id", "draft_year"]
].drop_duplicates().merge(
    results[["nfl_id", "draft_year"]].drop_duplicates(),
    on="nfl_id",
    how="left",
    suffixes=("_tracking", "_results"),
    validate="one_to_one"
)

mismatches = year_check[
    year_check["draft_year_tracking"]
    != year_check["draft_year_results"]
]

print("Draft-year mismatches:", len(mismatches))

if len(mismatches):
    print(mismatches.head(10).to_string(index=False))
    raise ValueError("Draft-year mismatch detected.")

tracking = tracking.sort_values(
    GROUP_COLUMNS + ["time"]
).reset_index(drop=True)


# ============================================================
# MOVEMENT CALCULATIONS
# ============================================================

print("\nCalculating movement variables...")

grouped = tracking.groupby(GROUP_COLUMNS, sort=False)

tracking["previous_x"] = grouped["x"].shift(1)
tracking["previous_y"] = grouped["y"].shift(1)
tracking["previous_time"] = grouped["time"].shift(1)

tracking["dx"] = tracking["x"] - tracking["previous_x"]
tracking["dy"] = tracking["y"] - tracking["previous_y"]

tracking["coordinate_step_distance"] = np.sqrt(
    tracking["dx"] ** 2 + tracking["dy"] ** 2
)

tracking["time_gap_seconds"] = (
    tracking["time"] - tracking["previous_time"]
).dt.total_seconds()

first_observation = tracking["previous_time"].isna()

tracking.loc[
    first_observation,
    "coordinate_step_distance"
] = np.nan


# ============================================================
# HEADING CALCULATIONS
# ============================================================

print("Calculating heading changes...")

tracking["movement_heading"] = np.degrees(
    np.arctan2(tracking["dy"], tracking["dx"])
)

tracking["movement_heading"] = (
    tracking["movement_heading"] + 360
) % 360

tracking.loc[
    first_observation
    | (tracking["coordinate_step_distance"] == 0),
    "movement_heading"
] = np.nan

tracking["previous_movement_heading"] = (
    tracking.groupby(GROUP_COLUMNS, sort=False)[
        "movement_heading"
    ].shift(1)
)

tracking["previous_step_distance"] = (
    tracking.groupby(GROUP_COLUMNS, sort=False)[
        "coordinate_step_distance"
    ].shift(1)
)

angle_difference = (
    tracking["movement_heading"]
    - tracking["previous_movement_heading"]
)

tracking["heading_change"] = (
    (angle_difference + 180) % 360
) - 180

tracking["heading_change"] = (
    tracking["heading_change"].abs()
)

tracking["valid_consecutive_steps"] = (
    tracking["coordinate_step_distance"].notna()
    & tracking["previous_step_distance"].notna()
    & tracking["movement_heading"].notna()
    & tracking["previous_movement_heading"].notna()
    & (tracking["time_gap_seconds"] > 0)
)

tracking.loc[
    ~tracking["valid_consecutive_steps"],
    "heading_change"
] = np.nan


# ============================================================
# ATTEMPT-LEVEL FEATURES
# ============================================================

print("\nBuilding attempt-level features...")

attempt_rows = []

for keys, group in tracking.groupby(
    GROUP_COLUMNS, sort=False
):

    group = group.sort_values("time")

    first = group.iloc[0]
    last = group.iloc[-1]

    duration = (
        last["time"] - first["time"]
    ).total_seconds()

    steps = group[
        "coordinate_step_distance"
    ].dropna()

    coordinate_path = steps.sum()

    net_displacement = np.sqrt(
        (last["x"] - first["x"]) ** 2
        + (last["y"] - first["y"]) ** 2
    )

    speed = group["s"].dropna()
    acceleration = group["a"].dropna()
    recorded_dis = group["dis"].dropna()

    row = {
        "nfl_id": keys[0],
        "event_id": keys[1],
        "drill_type": keys[2],
        "drill_name": keys[3],
        "attempt": keys[4],

        "draft_year": first["draft_year"],
        "combine_position": first["combine_position"],
        "nfl_position": first["nfl_position"],

        "observation_count": len(group),
        "duration_seconds": duration,

        "speed_mean": speed.mean(),
        "speed_median": speed.median(),
        "speed_max": speed.max(),
        "speed_std": speed.std(),

        "acceleration_mean": acceleration.mean(),
        "acceleration_median": acceleration.median(),
        "acceleration_max": acceleration.max(),
        "acceleration_min": acceleration.min(),
        "acceleration_std": acceleration.std(),

        "coordinate_path_length": coordinate_path,
        "net_displacement": net_displacement,

        "trajectory_straightness": (
            net_displacement / coordinate_path
            if coordinate_path > 0 else np.nan
        ),

        "mean_coordinate_step": steps.mean(),
        "median_coordinate_step": steps.median(),

        "recorded_dis_sum": recorded_dis.sum(),
        "recorded_dis_mean": recorded_dis.mean(),
        "recorded_dis_max": recorded_dis.max(),

        "coordinate_recorded_distance_ratio": (
            coordinate_path / recorded_dis.sum()
            if recorded_dis.sum() > 0 else np.nan
        ),

        "zero_distance_steps": (
            group["coordinate_step_distance"] == 0
        ).sum(),

        "valid_heading_observations": (
            group["valid_consecutive_steps"].sum()
        ),
    }

    for threshold in HEADING_THRESHOLDS:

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
            valid, "heading_change"
        ].dropna()

        suffix = str(threshold).replace(".", "_")

        row[f"heading_count_{suffix}"] = len(changes)

        row[f"heading_mean_{suffix}"] = (
            changes.mean() if len(changes) else np.nan
        )

        row[f"heading_median_{suffix}"] = (
            changes.median() if len(changes) else np.nan
        )

        row[f"heading_p90_{suffix}"] = (
            changes.quantile(0.90)
            if len(changes) else np.nan
        )

        row[f"heading_total_{suffix}"] = (
            changes.sum() if len(changes) else np.nan
        )

        row[f"heading_rate_per_second_{suffix}"] = (
            changes.sum() / duration
            if len(changes) and duration > 0
            else np.nan
        )

    attempt_rows.append(row)


attempt_features = pd.DataFrame(attempt_rows)


# ============================================================
# VALIDATION AND SAVE ATTEMPTS
# ============================================================

print("\nValidating attempt-level features...")

print("Attempt rows:", len(attempt_features))
print("Unique players:", attempt_features["nfl_id"].nunique())

duplicate_count = attempt_features.duplicated(
    GROUP_COLUMNS
).sum()

print("Duplicate attempt keys:", duplicate_count)

if duplicate_count:
    raise ValueError("Duplicate attempt keys found.")

attempt_features.to_csv(
    OUTPUT_DIR / "combine_attempt_features_final.csv",
    index=False
)


# ============================================================
# PLAYER-DRILL SUMMARY
# ============================================================

print("\nBuilding player-drill summaries...")

PLAYER_DRILL_KEYS = [
    "nfl_id",
    "draft_year",
    "combine_position",
    "nfl_position",
    "drill_type",
    "drill_name"
]

numeric_features = [
    c for c in attempt_features.select_dtypes(
        include=np.number
    ).columns
    if c not in ["nfl_id", "draft_year", "attempt"]
]

player_drill = (
    attempt_features
    .groupby(PLAYER_DRILL_KEYS, dropna=False)[numeric_features]
    .agg(["mean", "median", "std", "min", "max"])
)

player_drill.columns = [
    f"{feature}_{stat}"
    for feature, stat in player_drill.columns
]

player_drill = player_drill.reset_index()

attempt_counts = (
    attempt_features
    .groupby(PLAYER_DRILL_KEYS, dropna=False)
    .agg(
        attempt_count=("attempt", "nunique"),
        event_count=("event_id", "nunique")
    )
    .reset_index()
)

player_drill = player_drill.merge(
    attempt_counts,
    on=PLAYER_DRILL_KEYS,
    how="left",
    validate="one_to_one"
)

player_drill.to_csv(
    OUTPUT_DIR / "combine_player_drill_features.csv",
    index=False
)


# ============================================================
# DRILL SUMMARY
# ============================================================

print("\nBuilding drill summaries...")

drill_summary = (
    attempt_features
    .groupby(
        ["combine_position", "drill_type", "drill_name"],
        dropna=False
    )
    .agg(
        player_count=("nfl_id", "nunique"),
        attempt_count=("attempt", "size"),
        median_duration=("duration_seconds", "median"),
        median_speed_mean=("speed_mean", "median"),
        median_speed_max=("speed_max", "median"),
        median_acceleration_mean=(
            "acceleration_mean", "median"
        ),
        median_coordinate_path=(
            "coordinate_path_length", "median"
        ),
        median_net_displacement=(
            "net_displacement", "median"
        ),
        median_trajectory_straightness=(
            "trajectory_straightness", "median"
        )
    )
    .reset_index()
)

drill_summary.to_csv(
    OUTPUT_DIR / "combine_drill_feature_summary.csv",
    index=False
)


# ============================================================
# FEATURE COVERAGE
# ============================================================

print("\nBuilding feature coverage report...")

coverage = pd.DataFrame({
    "feature": attempt_features.columns,
    "total_attempts": len(attempt_features),
    "non_missing": [
        attempt_features[c].notna().sum()
        for c in attempt_features.columns
    ],
    "missing": [
        attempt_features[c].isna().sum()
        for c in attempt_features.columns
    ],
    "missing_percentage": [
        attempt_features[c].isna().mean() * 100
        for c in attempt_features.columns
    ]
})

coverage.to_csv(
    OUTPUT_DIR / "combine_feature_coverage.csv",
    index=False
)


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 65)
print("FINAL COMBINE MOVEMENT FEATURE ENGINEERING COMPLETE")
print("=" * 65)

print("Attempt-level rows:", len(attempt_features))
print("Player-drill rows:", len(player_drill))
print("Unique players:", attempt_features["nfl_id"].nunique())
print("Duplicate attempt keys:", duplicate_count)

print("\nOutput files:")

for file in sorted(OUTPUT_DIR.glob("*.csv")):
    print("-", file.name)

print("\nRaw tracking data preserved.")
print("No outlier removal or best-attempt selection.")
