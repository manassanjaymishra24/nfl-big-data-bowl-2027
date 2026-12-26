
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
# CREATE OL COHORT
# --------------------------------------------------

ol_cohort = combine.loc[
    combine["combine_position"] == "OL",
    ["nfl_id", "draft_year", "combine_position"]
].copy()

ol_cohort = ol_cohort.merge(
    players[["nfl_id", "nfl_position"]],
    on="nfl_id",
    how="left",
    validate="one_to_one"
)

ol_plays = plays.merge(
    ol_cohort[["nfl_id", "nfl_position"]],
    on="nfl_id",
    how="inner",
    validate="many_to_one"
)

# Use actual NFL season
ol_plays = ol_plays.merge(
    games[["game_id", "season"]],
    on="game_id",
    how="left",
    validate="many_to_one"
)

if ol_plays["season"].isna().any():
    raise ValueError("Some OL play records could not be matched to games.")

ol_plays["season"] = ol_plays["season"].astype(int)

print("\nOL cohort players:", ol_cohort["nfl_id"].nunique())
print("OL players with play records:", ol_plays["nfl_id"].nunique())
print("OL player-play records:", len(ol_plays))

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

grouped = ol_plays.groupby(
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
    "pressure_allowed",
    "sack_allowed",
    "extended_sack_allowed",
    "pass_rushers_encountered",
    "peak_pressure_probability_allowed",
    "time_to_pressure_allowed"
]

for field in observation_fields:
    metrics[field + "_observed_records"] = grouped[field].count()

# --------------------------------------------------
# PRESSURE ALLOWED
# --------------------------------------------------

metrics["pressure_allowed_true_records"] = grouped[
    "pressure_allowed"
].apply(positive_count)

# --------------------------------------------------
# SACK ALLOWED
# --------------------------------------------------

metrics["sack_allowed_sum"] = grouped[
    "sack_allowed"
].apply(numeric_sum)

metrics["sack_allowed_event_count"] = grouped[
    "sack_allowed"
].apply(numeric_positive_count)

metrics["sack_allowed_full_count"] = grouped[
    "sack_allowed"
].apply(lambda s: numeric_exact_count(s, 1.0))

metrics["sack_allowed_half_count"] = grouped[
    "sack_allowed"
].apply(lambda s: numeric_exact_count(s, 0.5))

# --------------------------------------------------
# EXTENDED SACK ALLOWED
# --------------------------------------------------

metrics["extended_sack_allowed_sum"] = grouped[
    "extended_sack_allowed"
].apply(numeric_sum)

metrics["extended_sack_allowed_event_count"] = grouped[
    "extended_sack_allowed"
].apply(numeric_positive_count)

metrics["extended_sack_allowed_full_count"] = grouped[
    "extended_sack_allowed"
].apply(lambda s: numeric_exact_count(s, 1.0))

metrics["extended_sack_allowed_half_count"] = grouped[
    "extended_sack_allowed"
].apply(lambda s: numeric_exact_count(s, 0.5))

# --------------------------------------------------
# PASS RUSHER EXPOSURE
# --------------------------------------------------

metrics["pass_rushers_encountered_sum"] = grouped[
    "pass_rushers_encountered"
].apply(numeric_sum)

metrics["pass_rushers_encountered_mean"] = grouped[
    "pass_rushers_encountered"
].apply(numeric_mean)

metrics["pass_rushers_encountered_median"] = grouped[
    "pass_rushers_encountered"
].apply(numeric_median)

# --------------------------------------------------
# PRESSURE PROBABILITY
# --------------------------------------------------

metrics["peak_pressure_probability_mean"] = grouped[
    "peak_pressure_probability_allowed"
].apply(numeric_mean)

metrics["peak_pressure_probability_median"] = grouped[
    "peak_pressure_probability_allowed"
].apply(numeric_median)

# --------------------------------------------------
# TIME TO PRESSURE
# --------------------------------------------------

metrics["time_to_pressure_allowed_mean"] = grouped[
    "time_to_pressure_allowed"
].apply(numeric_mean)

metrics["time_to_pressure_allowed_median"] = grouped[
    "time_to_pressure_allowed"
].apply(numeric_median)

metrics = metrics.reset_index()

# Add detailed roster position
metrics = metrics.merge(
    ol_cohort[["nfl_id", "nfl_position"]],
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

print("Building role and blocking distributions...")

role_counts = build_category_table(
    ol_plays,
    "lined_up_position",
    "lined_up_position"
)

# --------------------------------------------------
# BLOCKING DISTRIBUTIONS
# --------------------------------------------------

blocking_fields = [
    "pressure_allowed",
    "sack_allowed",
    "extended_sack_allowed",
    "pass_rushers_encountered"
]

blocking_tables = []

for field in blocking_fields:
    blocking_tables.append(
        build_category_table(
            ol_plays,
            field,
            field
        )
    )

blocking_counts = pd.concat(
    blocking_tables,
    ignore_index=True
)

# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

print("\nRunning validation checks...")

assert ol_cohort["nfl_id"].nunique() == 121
assert ol_plays["nfl_id"].nunique() == 120
assert len(ol_plays) == 107720

assert not metrics.duplicated(
    ["nfl_id", "season"]
).any()

expected_season_rows = {
    2023: 18641,
    2024: 36162,
    2025: 52917
}

actual_season_rows = (
    ol_plays.groupby("season")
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
    "pressure_allowed": 60186,
    "sack_allowed": 60186,
    "extended_sack_allowed": 60186,
    "pass_rushers_encountered": 60186,
    "peak_pressure_probability_allowed": 57618,
    "time_to_pressure_allowed": 4927
}

print("\nObservation coverage validation:")

for field, expected in expected_observations.items():
    actual = ol_plays[field].count()

    print(
        f"{field}: actual={actual:,}, "
        f"expected={expected:,}, "
        f"match={actual == expected}"
    )

# --------------------------------------------------
# SAVE OUTPUTS
# --------------------------------------------------

metrics.to_csv(
    BASE + r"\ol_player_season_metrics.csv",
    index=False
)

role_counts.to_csv(
    BASE + r"\ol_role_counts.csv",
    index=False
)

blocking_counts.to_csv(
    BASE + r"\ol_blocking_counts.csv",
    index=False
)

print("\nFiles generated successfully:")
print("1. ol_player_season_metrics.csv")
print("2. ol_role_counts.csv")
print("3. ol_blocking_counts.csv")

print("\nPlayer-season table shape:", metrics.shape)
print("Role table shape:", role_counts.shape)
print("Blocking table shape:", blocking_counts.shape)

print("\nOL metric construction complete.")
