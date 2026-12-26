
import pandas as pd
import numpy as np

# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

BASE = r"C:\Users\Lenovo\Desktop\nfl-big-data-bowl-2027\nfl-big-data-bowl-2027"

PLAY_FILE = BASE + r"\player_play.csv"
GAMES_FILE = BASE + r"\games.csv"
COMBINE_FILE = BASE + r"\combine_results.csv"
PLAYERS_FILE = BASE + r"\players.csv"

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading datasets...")

plays = pd.read_csv(PLAY_FILE, low_memory=False)
games = pd.read_csv(GAMES_FILE)
combine = pd.read_csv(COMBINE_FILE)
players = pd.read_csv(PLAYERS_FILE)

# --------------------------------------------------
# CREATE DB COHORT
# --------------------------------------------------

db_cohort = combine.loc[
    combine["combine_position"] == "DB",
    ["nfl_id", "draft_year", "combine_position"]
].copy()

db_cohort = db_cohort.merge(
    players[["nfl_id", "nfl_position"]],
    on="nfl_id",
    how="left",
    validate="one_to_one"
)

# Keep only DB cohort records
db_plays = plays.merge(
    db_cohort[["nfl_id", "nfl_position"]],
    on="nfl_id",
    how="inner",
    validate="many_to_one"
)

# Use actual NFL season from games.csv
db_plays = db_plays.merge(
    games[["game_id", "season"]],
    on="game_id",
    how="left",
    validate="many_to_one"
)

if db_plays["season"].isna().any():
    raise ValueError("Some DB play records could not be matched to games.")

db_plays["season"] = db_plays["season"].astype(int)

print("\nDB cohort players:", db_cohort["nfl_id"].nunique())
print("DB players with play records:", db_plays["nfl_id"].nunique())
print("DB player-play records:", len(db_plays))

# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def positive_count(series):
    """
    Count positive observations while preserving missingness.
    Handles Boolean and numeric 0/1 representations.
    """
    observed = series.dropna()

    if len(observed) == 0:
        return np.nan

    normalized = observed.astype(str).str.strip().str.lower()

    return int(normalized.isin(["true", "1", "1.0", "yes"]).sum())


def numeric_sum(series):
    values = pd.to_numeric(series, errors="coerce")
    return values.sum(min_count=1)


def numeric_positive_count(series, threshold=0):
    values = pd.to_numeric(series, errors="coerce").dropna()

    if len(values) == 0:
        return np.nan

    return int((values > threshold).sum())


def numeric_exact_count(series, value):
    values = pd.to_numeric(series, errors="coerce").dropna()

    if len(values) == 0:
        return np.nan

    return int((values == value).sum())


def numeric_mean(series):
    values = pd.to_numeric(series, errors="coerce")
    return values.mean()


def numeric_median(series):
    values = pd.to_numeric(series, errors="coerce")
    return values.median()


# --------------------------------------------------
# PLAYER-SEASON METRICS
# --------------------------------------------------

grouped = db_plays.groupby(
    ["nfl_id", "season"],
    sort=True
)

print("\nBuilding player-season metrics...")

metrics = grouped.size().rename(
    "player_play_records"
).to_frame()

# Observation coverage
observation_fields = [
    "lined_up_position",
    "team_coverage_man_zone",
    "team_coverage_type",
    "coverage_assignment",
    "coverage_assignment_at_snap",
    "blitzing",
    "unblocked_pressure",
    "quick_pressure",
    "time_to_pressure",
    "sack",
    "tackle",
    "tackle_for_loss",
    "caused_forced_fumble",
    "recovered_fumble"
]

for field in observation_fields:
    metrics[field + "_observed_records"] = grouped[field].count()

# Pass-rush metrics
metrics["blitzing_true_records"] = grouped["blitzing"].apply(
    positive_count
)

metrics["unblocked_pressure_true_records"] = grouped[
    "unblocked_pressure"
].apply(positive_count)

metrics["quick_pressure_true_records"] = grouped[
    "quick_pressure"
].apply(positive_count)

metrics["time_to_pressure_mean"] = grouped[
    "time_to_pressure"
].apply(numeric_mean)

metrics["time_to_pressure_median"] = grouped[
    "time_to_pressure"
].apply(numeric_median)

# Sack metrics
metrics["sack_sum"] = grouped["sack"].apply(numeric_sum)

metrics["sack_event_count"] = grouped["sack"].apply(
    numeric_positive_count
)

metrics["full_sack_count"] = grouped["sack"].apply(
    lambda s: numeric_exact_count(s, 1.0)
)

metrics["half_sack_count"] = grouped["sack"].apply(
    lambda s: numeric_exact_count(s, 0.5)
)

# Tackle metrics
metrics["tackle_sum"] = grouped["tackle"].apply(numeric_sum)

metrics["tackle_positive_records"] = grouped["tackle"].apply(
    lambda s: numeric_positive_count(s)
)

# Other defensive events
metrics["tackle_for_loss_true_records"] = grouped[
    "tackle_for_loss"
].apply(positive_count)

metrics["caused_forced_fumble_true_records"] = grouped[
    "caused_forced_fumble"
].apply(positive_count)

metrics["recovered_fumble_true_records"] = grouped[
    "recovered_fumble"
].apply(positive_count)

metrics = metrics.reset_index()

# Add roster position
metrics = metrics.merge(
    db_cohort[["nfl_id", "nfl_position"]],
    on="nfl_id",
    how="left",
    validate="many_to_one"
)

# --------------------------------------------------
# ROLE DISTRIBUTION
# --------------------------------------------------

def build_category_table(data, column, dimension):
    temp = data[["nfl_id", "season", column]].copy()

    temp["category"] = (
        temp[column]
        .fillna("[MISSING]")
        .astype(str)
    )

    result = (
        temp.groupby(
            ["nfl_id", "season", "category"],
            dropna=False
        )
        .size()
        .reset_index(name="record_count")
    )

    result["dimension"] = dimension

    return result[
        ["nfl_id", "season", "dimension", "category", "record_count"]
    ]


print("Building role and coverage distributions...")

role_counts = build_category_table(
    db_plays,
    "lined_up_position",
    "lined_up_position"
)

# --------------------------------------------------
# COVERAGE DISTRIBUTIONS
# --------------------------------------------------

coverage_fields = [
    "team_coverage_man_zone",
    "team_coverage_type",
    "coverage_assignment",
    "coverage_assignment_at_snap"
]

coverage_tables = []

for field in coverage_fields:
    coverage_tables.append(
        build_category_table(
            db_plays,
            field,
            field
        )
    )

coverage_counts = pd.concat(
    coverage_tables,
    ignore_index=True
)

# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

print("\nRunning validation checks...")

assert len(db_plays) == 84990
assert db_plays["nfl_id"].nunique() == 118
assert db_cohort["nfl_id"].nunique() == 122

assert not metrics.duplicated(
    ["nfl_id", "season"]
).any()

expected_season_rows = {
    2023: 11237,
    2024: 31543,
    2025: 42210
}

actual_season_rows = (
    db_plays.groupby("season")
    .size()
    .to_dict()
)

print("\nSeason record validation:")
for season, expected in expected_season_rows.items():
    actual = actual_season_rows.get(season, 0)

    print(
        f"{season}: actual={actual:,}, "
        f"expected={expected:,}, "
        f"match={actual == expected}"
    )

expected_observations = {
    "team_coverage_man_zone": 73196,
    "team_coverage_type": 73196,
    "coverage_assignment": 41970,
    "coverage_assignment_at_snap": 41647,
    "blitzing": 49748,
    "unblocked_pressure": 49394,
    "quick_pressure": 313,
    "time_to_pressure": 317,
    "sack": 49393,
    "tackle": 7338
}

print("\nObservation coverage validation:")

for field, expected in expected_observations.items():
    actual = db_plays[field].count()

    print(
        f"{field}: actual={actual:,}, "
        f"expected={expected:,}, "
        f"match={actual == expected}"
    )

# --------------------------------------------------
# SAVE OUTPUTS
# --------------------------------------------------

metrics.to_csv(
    BASE + r"\db_player_season_metrics.csv",
    index=False
)

role_counts.to_csv(
    BASE + r"\db_role_counts.csv",
    index=False
)

coverage_counts.to_csv(
    BASE + r"\db_coverage_counts.csv",
    index=False
)

print("\nFiles generated successfully:")
print("1. db_player_season_metrics.csv")
print("2. db_role_counts.csv")
print("3. db_coverage_counts.csv")

print("\nPlayer-season table shape:", metrics.shape)
print("Role table shape:", role_counts.shape)
print("Coverage table shape:", coverage_counts.shape)

print("\nDB metric construction complete.")
