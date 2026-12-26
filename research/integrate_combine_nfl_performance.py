
import pandas as pd
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

COMBINE_RESULTS = BASE_DIR / "combine_results.csv"

PLAYER_DRILL_FILE = (
    BASE_DIR
    / "final_combine_movement"
    / "combine_player_drill_features.csv"
)

METRIC_FILES = {
    "WR_TE": BASE_DIR / "wr_te_player_season_metrics.csv",
    "DB": BASE_DIR / "db_player_season_metrics.csv",
    "DL": BASE_DIR / "dl_player_season_metrics.csv",
    "OL": BASE_DIR / "ol_player_season_metrics.csv",
}

POSITION_MAPPING = {
    "WR_TE": ["WR", "TE"],
    "DB": ["DB"],
    "DL": ["DL"],
    "OL": ["OL"],
}

OUTPUT_DIR = BASE_DIR / "integrated_player_performance"
OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================
# LOAD COMBINE DATA
# ============================================================

print("\nLoading combine results...")

combine = pd.read_csv(COMBINE_RESULTS)

print("Combine players:", combine["nfl_id"].nunique())

if combine["nfl_id"].duplicated().any():
    raise ValueError(
        "combine_results.csv contains duplicate nfl_id values."
    )

# Prefix combine fields to avoid collisions with
# NFL performance fields.
combine = combine.rename(
    columns={
        col: f"combine_{col}"
        for col in combine.columns
        if col != "nfl_id"
    }
)


# ============================================================
# LOAD PLAYER-DRILL FEATURES
# ============================================================

print("\nLoading player-drill features...")

player_drill = pd.read_csv(PLAYER_DRILL_FILE)

print("Player-drill rows:", len(player_drill))
print(
    "Unique players:",
    player_drill["nfl_id"].nunique()
)

# Ensure the player-drill grain is unique.
drill_key_columns = [
    "nfl_id",
    "drill_type",
    "drill_name",
]

if player_drill.duplicated(drill_key_columns).any():
    raise ValueError(
        "Duplicate player-drill keys found."
    )

# Prefix all drill fields except nfl_id.
player_drill = player_drill.rename(
    columns={
        col: f"combine_drill_{col}"
        for col in player_drill.columns
        if col != "nfl_id"
    }
)


# ============================================================
# PROCESS EACH POSITION GROUP
# ============================================================

audit_rows = []

for position_group, metric_file in METRIC_FILES.items():

    print("\n" + "=" * 65)
    print("PROCESSING:", position_group)
    print("=" * 65)

    if not metric_file.exists():
        raise FileNotFoundError(
            f"Missing metric file: {metric_file}"
        )

    metrics = pd.read_csv(metric_file)

    if "nfl_id" not in metrics.columns:
        raise ValueError(
            f"{position_group}: nfl_id column missing."
        )

    print("Performance rows:", len(metrics))
    print(
        "Performance players:",
        metrics["nfl_id"].nunique()
    )

    # --------------------------------------------------------
    # CHECK PLAYER-SEASON GRAIN
    # --------------------------------------------------------

    if "season" in metrics.columns:

        duplicate_seasons = metrics.duplicated(
            ["nfl_id", "season"]
        ).sum()

        print(
            "Duplicate player-season keys:",
            duplicate_seasons
        )

        if duplicate_seasons:
            raise ValueError(
                f"{position_group}: duplicate player-season keys."
            )

    else:
        print(
            "WARNING: No exact 'season' column found. "
            "Inspect the source metric schema."
        )

    # --------------------------------------------------------
    # JOIN COMBINE PHYSICAL / NGS FEATURES
    # --------------------------------------------------------

    player_season = metrics.merge(
        combine,
        on="nfl_id",
        how="left",
        validate="many_to_one",
        indicator="_combine_match",
    )

    player_season["combine_match_status"] = (
        player_season["_combine_match"]
        .map({
            "both": "MATCHED",
            "left_only": "NO_COMBINE_MATCH",
        })
    )

    player_season = player_season.drop(
        columns=["_combine_match"]
    )

    matched_players = (
        player_season.loc[
            player_season["combine_match_status"] == "MATCHED",
            "nfl_id",
        ].nunique()
    )

    print("Matched combine players:", matched_players)

    # --------------------------------------------------------
    # SAVE PLAYER-SEASON DATASET
    # --------------------------------------------------------

    season_output = (
        OUTPUT_DIR
        / f"{position_group.lower()}_player_season_integrated.csv"
    )

    player_season.to_csv(
        season_output,
        index=False,
    )

    print("Saved:", season_output.name)

    # --------------------------------------------------------
    # FILTER DRILL DATA TO THE APPROPRIATE COHORT
    # --------------------------------------------------------

    expected_positions = POSITION_MAPPING[position_group]

    position_drills = player_drill[
        player_drill["combine_drill_combine_position"].isin(
            expected_positions
        )
    ].copy()

    print(
        "Relevant player-drill rows:",
        len(position_drills)
    )

    print(
        "Players with drill data:",
        position_drills["nfl_id"].nunique()
    )

    # --------------------------------------------------------
    # CREATE PLAYER-SEASON-DRILL PANEL
    # --------------------------------------------------------

    # Each performance season is repeated across the player's
    # relevant drill records. This is intentional.
    # It creates a long-form player-season-drill panel.

    drill_panel = player_season.merge(
        position_drills,
        on="nfl_id",
        how="left",
        indicator="_drill_match",
    )

    drill_panel["drill_match_status"] = (
        drill_panel["_drill_match"]
        .map({
            "both": "MATCHED",
            "left_only": "NO_DRILL_MATCH",
        })
    )

    drill_panel = drill_panel.drop(
        columns=["_drill_match"]
    )

    drill_output = (
        OUTPUT_DIR
        / f"{position_group.lower()}_player_season_drill_panel.csv"
    )

    drill_panel.to_csv(
        drill_output,
        index=False,
    )

    print("Panel rows:", len(drill_panel))
    print("Saved:", drill_output.name)

    # --------------------------------------------------------
    # INTEGRATION AUDIT
    # --------------------------------------------------------

    audit_rows.append({
        "position_group": position_group,

        "performance_rows": len(metrics),

        "performance_players": (
            metrics["nfl_id"].nunique()
        ),

        "matched_combine_players": matched_players,

        "unmatched_combine_players": (
            metrics["nfl_id"].nunique()
            - matched_players
        ),

        "relevant_drill_players": (
            position_drills["nfl_id"].nunique()
        ),

        "player_drill_rows": len(position_drills),

        "player_season_rows": len(player_season),

        "player_season_drill_rows": len(drill_panel),

        "unmatched_drill_rows": (
            drill_panel["drill_match_status"]
            == "NO_DRILL_MATCH"
        ).sum(),
    })


# ============================================================
# SAVE INTEGRATION AUDIT
# ============================================================

audit = pd.DataFrame(audit_rows)

audit_file = OUTPUT_DIR / "integration_audit.csv"

audit.to_csv(
    audit_file,
    index=False,
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("COMBINE + NFL PERFORMANCE INTEGRATION COMPLETE")
print("=" * 65)

print(audit.to_string(index=False))

print("\nOutput directory:", OUTPUT_DIR)

print("\nGenerated files:")

for file in sorted(OUTPUT_DIR.glob("*.csv")):
    print("-", file.name)

print("\nOriginal source datasets preserved.")
print("No performance metrics or combine features discarded.")
