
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
# CREATE DL COHORT
# --------------------------------------------------

dl_cohort = combine.loc[
    combine["combine_position"] == "DL",
    ["nfl_id", "draft_year", "combine_position"]
].copy()

dl_cohort = dl_cohort.merge(
    players[["nfl_id", "nfl_position"]],
    on="nfl_id",
    how="left",
    validate="one_to_one"
)

dl_plays = plays.merge(
    dl_cohort[["nfl_id", "nfl_position"]],
    on="nfl_id",
    how="inner",
    validate="many_to_one"
)

# Use actual NFL season
dl_plays = dl_plays.merge(
    games[["game_id", "season"]],
    on="game_id",
    how="left",
    validate="many_to_one"
)

if dl_plays["season"].isna().any():
    raise ValueError("Some DL play records could not be matched to games.")

dl_plays["season"] = dl_plays["season"].astype(int)

print("\nDL cohort players:", dl_cohort["nfl_id"].nunique())
print("DL players with play records:", dl_plays["nfl_id"].nunique())
print("DL player-play records:", len(dl_plays))

# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def positive_count(series):
    observed = series.dropna()

    if len(observed) == 0:
        return np.nan

    normalized = observed.astype(str).str.strip().str.lower()

    return int(
        normalized.isin(["true", "1", "1.0", "yes"]).sum()
    )


def numeric_sum(series):
    values = pd.to_numeric(series, errors="coerce")
    return values.sum(min_count=1)


def numeric_positive_count(series):
    values = pd.to_numeric(series, errors="coerce").dropna()

    if len(values) == 0:
        return np.nan

    return int((values > 0).sum())


def numeric_exact_count(series, value):
    values = pd.to_numeric(series, errors="coerce").dropna()

    if len(values) == 0:
        return np.nan

    return int((values == value).sum())


def numeric_mean(series):
    return pd.to_numeric(series, errors="coerce").mean()


def numeric_median(series):
    return pd.to_numeric(series, errors="coerce").median()


# --------------------------------------------------
# PLAYER-SEASON METRICS
# --------------------------------------------------

grouped = dl_plays.groupby(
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

# --------------------------------------------------
# PASS-RUSH METRICS
# --------------------------------------------------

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

# --------------------------------------------------
# SACK METRICS
# --------------------------------------------------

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

# --------------------------------------------------
# TACKLE AND OTHER DEFENSIVE EVENTS
# --------------------------------------------------

metrics["tackle_sum"] = grouped["tackle"].apply(numeric_sum)

metrics["tackle_positive_records"] = grouped["tackle"].apply(
    numeric_positive_count
)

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

# Add detailed roster position
metrics = metrics.merge(
    dl_cohort[["nfl_id", "nfl_position"]],
    on="nfl_id",
    how="left",
    validate="many_to_one"
)

# --------------------------------------------------
# CATEGORY DISTRIBUTION HELPER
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


# --------------------------------------------------
# ROLE DISTRIBUTION
# --------------------------------------------------

print("Building role and coverage distributions...")

role_counts = build_category_table(
    dl_plays,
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
            dl_plays,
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

assert dl_cohort["nfl_id"].nunique() == 118
assert dl_plays["nfl_id"].nunique() == 115
assert len(dl_plays) == 68235

assert not metrics.duplicated(
    ["nfl_id", "season"]
).any()

expected_season_rows = {
    2023: 10183,
    2024: 22494,
    2025: 35558
}

actual_season_rows = (
    dl_plays.groupby("season")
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
    "team_coverage_man_zone": 57717,
    "team_coverage_type": 57717,
    "blitzing": 37583,
    "unblocked_pressure": 37438,
    "quick_pressure": 3450,
    "time_to_pressure": 3487,
    "sack": 37436,
    "tackle": 4354,
    "tackle_for_loss": 4354,
    "caused_forced_fumble": 4354,
    "recovered_fumble": 949
}

print("\nObservation coverage validation:")

for field, expected in expected_observations.items():
    actual = dl_plays[field].count()

    print(
        f"{field}: actual={actual:,}, "
        f"expected={expected:,}, "
        f"match={actual == expected}"
    )

# --------------------------------------------------
# SAVE OUTPUTS
# --------------------------------------------------

metrics.to_csv(
    BASE + r"\dl_player_season_metrics.csv",
    index=False
)

role_counts.to_csv(
    BASE + r"\dl_role_counts.csv",
    index=False
)

coverage_counts.to_csv(
    BASE + r"\dl_coverage_counts.csv",
    index=False
)

print("\nFiles generated successfully:")
print("1. dl_player_season_metrics.csv")
print("2. dl_role_counts.csv")
print("3. dl_coverage_counts.csv")

print("\nPlayer-season table shape:", metrics.shape)
print("Role table shape:", role_counts.shape)
print("Coverage table shape:", coverage_counts.shape)

print("\nDL metric construction complete.")
