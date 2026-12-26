
import pandas as pd
import numpy as np

# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

BASE = r"C:\Users\Lenovo\Desktop\nfl-big-data-bowl-2027\nfl-big-data-bowl-2027"

TRACKING_FILE = BASE + r"\combine_tracking.csv"
COMBINE_FILE = BASE + r"\combine_results.csv"
PLAYERS_FILE = BASE + r"\players.csv"

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading datasets...")

tracking = pd.read_csv(TRACKING_FILE, low_memory=False)
combine = pd.read_csv(COMBINE_FILE)
players = pd.read_csv(PLAYERS_FILE)

print("Original tracking rows:", len(tracking))

# --------------------------------------------------
# FILTER PLAYER OBSERVATIONS
# --------------------------------------------------

player_tracking = tracking.loc[
    tracking["entity_type"] == "PLAYER"
].copy()

print("Player observations:", len(player_tracking))
print("Unique tracked players:", player_tracking["nfl_id"].nunique())

# --------------------------------------------------
# DATA TYPE CONVERSION
# --------------------------------------------------

numeric_fields = ["x", "y", "s", "a", "dis", "dir"]

for field in numeric_fields:
    player_tracking[field] = pd.to_numeric(
        player_tracking[field],
        errors="coerce"
    )

player_tracking["time"] = pd.to_datetime(
    player_tracking["time"],
    errors="coerce"
)

if player_tracking["time"].isna().any():
    raise ValueError("Invalid timestamps found.")

if player_tracking[numeric_fields].isna().any().any():
    raise ValueError("Missing or invalid numeric tracking values found.")

# --------------------------------------------------
# ADD PLAYER METADATA
# --------------------------------------------------

metadata = combine[
    ["nfl_id", "draft_year", "combine_position"]
].merge(
    players[["nfl_id", "nfl_position"]],
    on="nfl_id",
    how="left",
    validate="one_to_one"
)

player_tracking = player_tracking.merge(
    metadata,
    on="nfl_id",
    how="left",
    validate="many_to_one"
)

if player_tracking["combine_position"].isna().any():
    raise ValueError("Some tracking players lack combine metadata.")

# --------------------------------------------------
# GROUPING KEYS
# --------------------------------------------------

GROUP_KEYS = [
    "nfl_id",
    "event_id",
    "drill_type",
    "drill_name",
    "attempt"
]

player_tracking = player_tracking.sort_values(
    GROUP_KEYS + ["time"]
).reset_index(drop=True)

# --------------------------------------------------
# FEATURE EXTRACTION
# --------------------------------------------------

def extract_features(group):

    group = group.sort_values("time")

    x = group["x"].to_numpy(dtype=float)
    y = group["y"].to_numpy(dtype=float)

    speed = group["s"].to_numpy(dtype=float)
    acceleration = group["a"].to_numpy(dtype=float)
    recorded_dis = group["dis"].to_numpy(dtype=float)

    timestamps = group["time"]

    # Coordinate changes between observations
    dx = np.diff(x)
    dy = np.diff(y)

    # Distance between consecutive coordinates
    step_distance = np.hypot(dx, dy)

    # Total coordinate-based path length
    path_length = step_distance.sum()

    # Straight-line displacement
    net_displacement = np.hypot(
        x[-1] - x[0],
        y[-1] - y[0]
    )

    # Movement efficiency
    if path_length > 0:
        movement_efficiency = net_displacement / path_length
    else:
        movement_efficiency = np.nan

    # Direction of movement derived from coordinates
    moving_steps = step_distance > 0

    headings = np.degrees(
        np.arctan2(dy[moving_steps], dx[moving_steps])
    )

    # Angular changes, accounting for 0/360-degree wraparound
    if len(headings) >= 2:
        heading_changes = (
            np.diff(headings) + 180
        ) % 360 - 180

        absolute_turns = np.abs(heading_changes)

        total_heading_change = absolute_turns.sum()
        mean_heading_change = absolute_turns.mean()
        max_heading_change = absolute_turns.max()

    else:
        total_heading_change = np.nan
        mean_heading_change = np.nan
        max_heading_change = np.nan

    # Duration
    duration_seconds = (
        timestamps.iloc[-1] - timestamps.iloc[0]
    ).total_seconds()

    return pd.Series({

        "observation_count": len(group),

        "duration_seconds": duration_seconds,

        # Recorded speed
        "speed_mean": speed.mean(),
        "speed_max": speed.max(),
        "speed_std": speed.std(ddof=0),

        # Recorded acceleration
        "acceleration_mean": acceleration.mean(),
        "acceleration_max": acceleration.max(),
        "acceleration_min": acceleration.min(),
        "acceleration_std": acceleration.std(ddof=0),

        # Coordinate-derived movement
        "coordinate_path_length": path_length,
        "net_displacement": net_displacement,
        "movement_efficiency": movement_efficiency,

        "mean_step_distance": (
            step_distance.mean()
            if len(step_distance) > 0 else np.nan
        ),

        # Coordinate-derived heading changes
        "total_heading_change": total_heading_change,
        "mean_heading_change": mean_heading_change,
        "max_heading_change": max_heading_change,

        # Recorded distance field
        "recorded_dis_mean": recorded_dis.mean(),
        "recorded_dis_sum": recorded_dis.sum()

    })


print("\nExtracting player-attempt features...")

features = (
    player_tracking
    .groupby(GROUP_KEYS, sort=False, dropna=False)
    .apply(extract_features, include_groups=False)
    .reset_index()
)

# --------------------------------------------------
# ADD PLAYER METADATA TO FEATURE TABLE
# --------------------------------------------------

features = features.merge(
    metadata,
    on="nfl_id",
    how="left",
    validate="many_to_one"
)

# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

print("\nRunning validation checks...")

assert len(player_tracking) == 431094
assert player_tracking["nfl_id"].nunique() == 510

assert not features.duplicated(GROUP_KEYS).any()

assert features["observation_count"].sum() == 431094

valid_efficiency = features[
    "movement_efficiency"
].dropna()

assert (
    (valid_efficiency >= 0) &
    (valid_efficiency <= 1.000001)
).all()

print("Player observations:", len(player_tracking))
print("Unique players:", player_tracking["nfl_id"].nunique())
print("Player-attempt sequences:", len(features))
print(
    "Total observations represented:",
    int(features["observation_count"].sum())
)

print(
    "Duplicate player-attempt keys:",
    features.duplicated(GROUP_KEYS).sum()
)

print(
    "Missing movement efficiency values:",
    features["movement_efficiency"].isna().sum()
)

# --------------------------------------------------
# DRILL SUMMARY
# --------------------------------------------------

summary = (
    features
    .groupby(
        ["combine_position", "drill_type", "drill_name"],
        dropna=False
    )
    .agg(
        sequence_count=("nfl_id", "size"),
        unique_players=("nfl_id", "nunique"),

        mean_duration=("duration_seconds", "mean"),

        mean_speed=("speed_mean", "mean"),
        mean_max_speed=("speed_max", "mean"),

        mean_acceleration=("acceleration_mean", "mean"),
        mean_max_acceleration=("acceleration_max", "mean"),

        mean_path_length=("coordinate_path_length", "mean"),
        mean_net_displacement=("net_displacement", "mean"),

        mean_movement_efficiency=("movement_efficiency", "mean"),

        mean_total_heading_change=("total_heading_change", "mean")
    )
    .reset_index()
)

# --------------------------------------------------
# SAVE OUTPUTS
# --------------------------------------------------

features.to_csv(
    BASE + r"\combine_tracking_attempt_features.csv",
    index=False
)

summary.to_csv(
    BASE + r"\combine_tracking_drill_summary.csv",
    index=False
)

print("\nFiles generated successfully:")

print("1. combine_tracking_attempt_features.csv")
print("2. combine_tracking_drill_summary.csv")

print("\nAttempt feature table shape:", features.shape)
print("Drill summary shape:", summary.shape)

print("\nCombine tracking feature extraction complete.")
