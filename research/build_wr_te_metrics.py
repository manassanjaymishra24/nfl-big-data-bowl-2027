
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

PLAYERS_FILE = BASE_DIR / "players.csv"
COMBINE_FILE = BASE_DIR / "combine_results.csv"
PLAYER_PLAY_FILE = BASE_DIR / "player_play.csv"
GAMES_FILE = BASE_DIR / "games.csv"

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

players = pd.read_csv(PLAYERS_FILE)
combine = pd.read_csv(COMBINE_FILE)
player_play = pd.read_csv(PLAYER_PLAY_FILE)
games = pd.read_csv(GAMES_FILE)

# --------------------------------------------------
# BUILD WR / TE COHORT
# --------------------------------------------------

cohort = combine[
    combine["combine_position"].isin(["WR", "TE"])
][["nfl_id", "draft_year", "combine_position"]].copy()

cohort = cohort.merge(
    players[["nfl_id", "nfl_position"]],
    on="nfl_id",
    how="left",
    validate="one_to_one"
)

# --------------------------------------------------
# ATTACH NFL SEASON
# --------------------------------------------------

player_play = player_play.merge(
    games[["game_id", "season"]],
    on="game_id",
    how="left",
    validate="many_to_one"
)

if player_play["season"].isna().any():
    raise ValueError("Some player-play records have no matching NFL season.")

# --------------------------------------------------
# FILTER WR / TE PLAYERS
# --------------------------------------------------

data = player_play.merge(
    cohort,
    on="nfl_id",
    how="inner",
    validate="many_to_one"
)

# Preserve original player-play records.
# No rows are removed based on missing metric values.

# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def count_pass_result(group, value):
    return (group["pass_result"] == value).sum()


def sum_available(series):
    return series.sum(min_count=1)


# --------------------------------------------------
# PLAYER-SEASON METRICS
# --------------------------------------------------

records = []

for (nfl_id, season), group in data.groupby(
    ["nfl_id", "season"],
    sort=True
):

    player_info = cohort.loc[
        cohort["nfl_id"] == nfl_id
    ].iloc[0]

    # Targeted records
    targeted = group[group["target"] == True]

    # C-coded targeted records
    c_targeted = targeted[
        targeted["pass_result"] == "C"
    ]

    # Records with actual receiving outcome values
    receiving_records = c_targeted[
        c_targeted["rec_yards"].notna()
    ]

    yac_records = c_targeted[
        c_targeted["yards_after_catch"].notna()
    ]

    record = {
        "nfl_id": nfl_id,
        "season": season,
        "draft_year": player_info["draft_year"],
        "combine_position": player_info["combine_position"],
        "nfl_position": player_info["nfl_position"],

        # Opportunity
        "player_play_records": len(group),
        "target_count": len(targeted),
        "non_target_count": (group["target"] == False).sum(),

        # Raw pass-result categories
        "pass_result_C": count_pass_result(group, "C"),
        "pass_result_I": count_pass_result(group, "I"),
        "pass_result_IN": count_pass_result(group, "IN"),
        "pass_result_R": count_pass_result(group, "R"),
        "pass_result_S": count_pass_result(group, "S"),

        # C-coded targeted records
        "c_target_count": len(c_targeted),

        # Receiving outcomes
        "rec_yards_record_count": len(receiving_records),
        "total_recorded_rec_yards": sum_available(
            receiving_records["rec_yards"]
        ),

        "yac_record_count": len(yac_records),
        "total_recorded_yac": sum_available(
            yac_records["yards_after_catch"]
        ),

        # Mean values use populated outcome records as denominator
        "mean_rec_yards_per_populated_C_target": (
            receiving_records["rec_yards"].mean()
        ),

        "mean_yac_per_populated_C_target": (
            yac_records["yards_after_catch"].mean()
        ),

        # Route coverage
        "route_records_populated": group["route_ran"].notna().sum(),

        # Alignment coverage
        "alignment_records_populated": (
            group["lined_up_position"].notna().sum()
        )
    }

    records.append(record)


metrics = pd.DataFrame(records)

# --------------------------------------------------
# ROUTE COUNTS
# --------------------------------------------------

route_counts = (
    data.groupby(
        ["nfl_id", "season", "route_ran"],
        dropna=False
    )
    .size()
    .reset_index(name="route_record_count")
)

route_counts = route_counts.merge(
    cohort[["nfl_id", "combine_position"]],
    on="nfl_id",
    how="left",
    validate="many_to_one"
)

# --------------------------------------------------
# ALIGNMENT COUNTS
# --------------------------------------------------

alignment_counts = (
    data.groupby(
        ["nfl_id", "season", "lined_up_position"],
        dropna=False
    )
    .size()
    .reset_index(name="alignment_record_count")
)

alignment_counts = alignment_counts.merge(
    cohort[["nfl_id", "combine_position"]],
    on="nfl_id",
    how="left",
    validate="many_to_one"
)

# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

print("\n========== VALIDATION ==========")

print("WR / TE cohort:", len(cohort))
print("Player-play records:", len(data))
print("Unique players with records:", data["nfl_id"].nunique())

print("\nPlayer-season rows:", len(metrics))
print("Duplicate player-season keys:",
      metrics.duplicated(["nfl_id", "season"]).sum())

print("\nPosition distribution:")
print(metrics["combine_position"].value_counts())

print("\nSeason distribution:")
print(metrics["season"].value_counts().sort_index())

print("\nReceiving outcome coverage:")
print(
    metrics.groupby("combine_position")[
        [
            "c_target_count",
            "rec_yards_record_count",
            "yac_record_count"
        ]
    ].sum()
)

# Check whether C-coded target counts and receiving outcome
# counts match. Any mismatch must be investigated.
print("\nC-coded target vs receiving record differences:")
print(
    metrics.groupby("combine_position").agg(
        c_targets=("c_target_count", "sum"),
        receiving_records=("rec_yards_record_count", "sum"),
        yac_records=("yac_record_count", "sum")
    )
)

# --------------------------------------------------
# SAVE OUTPUTS
# --------------------------------------------------

metrics.to_csv(
    BASE_DIR / "wr_te_player_season_metrics.csv",
    index=False
)

route_counts.to_csv(
    BASE_DIR / "wr_te_route_counts.csv",
    index=False
)

alignment_counts.to_csv(
    BASE_DIR / "wr_te_alignment_counts.csv",
    index=False
)

print("\n========== FILES CREATED ==========")
print("wr_te_player_season_metrics.csv")
print("wr_te_route_counts.csv")
print("wr_te_alignment_counts.csv")

print("\nMetric generation completed.")
