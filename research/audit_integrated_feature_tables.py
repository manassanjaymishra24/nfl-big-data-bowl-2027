
import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "integrated_player_performance"

OUTPUT_DIR = BASE_DIR / "integrated_feature_audit"
OUTPUT_DIR.mkdir(exist_ok=True)

POSITION_FILES = {
    "WR_TE": "wr_te_player_season_integrated.csv",
    "DB": "db_player_season_integrated.csv",
    "DL": "dl_player_season_integrated.csv",
    "OL": "ol_player_season_integrated.csv",
}

PANEL_FILES = {
    "WR_TE": "wr_te_player_season_drill_panel.csv",
    "DB": "db_player_season_drill_panel.csv",
    "DL": "dl_player_season_drill_panel.csv",
    "OL": "ol_player_season_drill_panel.csv",
}

IDENTIFIER_COLUMNS = {
    "nfl_id",
    "season",
    "draft_year",
    "combine_draft_year",
    "event_id",
    "game_id",
    "play_id",
    "attempt",
    "week",
}

EXPOSURE_TERMS = [
    "snap",
    "game",
    "target",
    "route",
    "play",
    "attempt",
    "opportunit",
    "active",
    "start",
    "participation",
]

# ============================================================
# HELPERS
# ============================================================

def classify_feature(column):

    name = column.lower()

    if name.startswith("combine_drill_"):
        return "COMBINE_MOVEMENT_PREDICTOR"

    if name.startswith("combine_"):
        return "COMBINE_PHYSICAL_OR_NGS_PREDICTOR"

    if any(term in name for term in EXPOSURE_TERMS):
        return "POTENTIAL_EXPOSURE_OR_OPPORTUNITY"

    if column in IDENTIFIER_COLUMNS:
        return "IDENTIFIER_OR_TIME"

    if (
        "status" in name
        or "match" in name
    ):
        return "DATA_QUALITY_OR_STATUS"

    return "NFL_PERFORMANCE_OR_CONTEXT"


def safe_numeric_summary(series):

    values = pd.to_numeric(
        series,
        errors="coerce"
    ).dropna()

    if values.empty:
        return {
            "mean": np.nan,
            "std": np.nan,
            "min": np.nan,
            "median": np.nan,
            "max": np.nan,
            "zero_count": 0,
            "negative_count": 0,
            "positive_count": 0,
            "unique_values": 0,
        }

    return {
        "mean": values.mean(),
        "std": values.std(),
        "min": values.min(),
        "median": values.median(),
        "max": values.max(),
        "zero_count": (values == 0).sum(),
        "negative_count": (values < 0).sum(),
        "positive_count": (values > 0).sum(),
        "unique_values": values.nunique(),
    }


# ============================================================
# MAIN AUDIT
# ============================================================

column_inventory = []
numeric_summary_rows = []
season_summary_rows = []
panel_audit_rows = []
overall_audit_rows = []

for position, filename in POSITION_FILES.items():

    print("\n" + "=" * 70)
    print("AUDITING:", position)
    print("=" * 70)

    file_path = INPUT_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    df = pd.read_csv(file_path)

    print("Rows:", len(df))
    print("Columns:", len(df.columns))
    print("Players:", df["nfl_id"].nunique())

    # --------------------------------------------------------
    # 1. PLAYER-SEASON GRAIN
    # --------------------------------------------------------

    if "season" in df.columns:

        duplicate_count = df.duplicated(
            ["nfl_id", "season"]
        ).sum()

        print("Duplicate player-season keys:", duplicate_count)

        if duplicate_count:
            raise ValueError(
                f"{position}: duplicate player-season keys."
            )

        for season, group in df.groupby("season"):

            season_summary_rows.append({
                "position_group": position,
                "season": season,
                "player_season_rows": len(group),
                "unique_players": group["nfl_id"].nunique(),
            })

    else:
        duplicate_count = np.nan
        print("WARNING: season column not found.")

    # --------------------------------------------------------
    # 2. COLUMN INVENTORY AND MISSINGNESS
    # --------------------------------------------------------

    for column in df.columns:

        series = df[column]

        column_inventory.append({
            "position_group": position,
            "column": column,
            "dtype": str(series.dtype),
            "feature_category": classify_feature(column),
            "total_rows": len(df),
            "non_missing": series.notna().sum(),
            "missing": series.isna().sum(),
            "missing_percentage": (
                series.isna().mean() * 100
            ),
            "unique_values": series.nunique(dropna=True),
        })

        if pd.api.types.is_numeric_dtype(series):

            summary = safe_numeric_summary(series)

            numeric_summary_rows.append({
                "position_group": position,
                "column": column,
                **summary,
            })

    # --------------------------------------------------------
    # 3. MATCHING STATUS
    # --------------------------------------------------------

    if "combine_match_status" in df.columns:

        print("\nCombine matching:")
        print(
            df["combine_match_status"]
            .value_counts(dropna=False)
            .to_string()
        )

    # --------------------------------------------------------
    # 4. POTENTIAL EXPOSURE VARIABLES
    # --------------------------------------------------------

    exposure_columns = [
        column for column in df.columns
        if any(
            term in column.lower()
            for term in EXPOSURE_TERMS
        )
        and pd.api.types.is_numeric_dtype(df[column])
    ]

    print("\nPotential exposure variables:")

    for column in exposure_columns:

        values = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        print(
            f"{column}: "
            f"non-missing={values.notna().sum()}, "
            f"zero={(values == 0).sum()}, "
            f"missing={values.isna().sum()}"
        )

    # --------------------------------------------------------
    # 5. PLAYER-SEASON SUMMARY
    # --------------------------------------------------------

    overall_audit_rows.append({
        "position_group": position,
        "rows": len(df),
        "unique_players": df["nfl_id"].nunique(),
        "columns": len(df.columns),
        "duplicate_player_season_keys": duplicate_count,
        "combine_matches": (
            (df["combine_match_status"] == "MATCHED").sum()
            if "combine_match_status" in df.columns
            else np.nan
        ),
    })

    # --------------------------------------------------------
    # 6. AUDIT DRILL PANEL
    # --------------------------------------------------------

    panel_path = INPUT_DIR / PANEL_FILES[position]

    panel = pd.read_csv(panel_path)

    print("\nDrill panel rows:", len(panel))

    panel_key = [
        "nfl_id",
        "season",
        "combine_drill_drill_type",
        "combine_drill_drill_name",
    ]

    available_panel_key = [
        column for column in panel_key
        if column in panel.columns
    ]

    if len(available_panel_key) == len(panel_key):

        panel_duplicates = panel.duplicated(
            available_panel_key
        ).sum()

    else:
        panel_duplicates = np.nan

    panel_audit_rows.append({
        "position_group": position,
        "panel_rows": len(panel),
        "unique_players": panel["nfl_id"].nunique(),
        "duplicate_player_season_drill_keys": (
            panel_duplicates
        ),
        "unmatched_drill_rows": (
            (panel["drill_match_status"] == "NO_DRILL_MATCH").sum()
            if "drill_match_status" in panel.columns
            else np.nan
        ),
    })

    print(
        "Duplicate player-season-drill keys:",
        panel_duplicates
    )


# ============================================================
# SAVE AUDIT OUTPUTS
# ============================================================

inventory = pd.DataFrame(column_inventory)

numeric_summary = pd.DataFrame(numeric_summary_rows)

season_summary = pd.DataFrame(season_summary_rows)

panel_audit = pd.DataFrame(panel_audit_rows)

overall_audit = pd.DataFrame(overall_audit_rows)

inventory.to_csv(
    OUTPUT_DIR / "integrated_column_inventory.csv",
    index=False
)

numeric_summary.to_csv(
    OUTPUT_DIR / "integrated_numeric_summary.csv",
    index=False
)

season_summary.to_csv(
    OUTPUT_DIR / "integrated_season_summary.csv",
    index=False
)

panel_audit.to_csv(
    OUTPUT_DIR / "integrated_drill_panel_audit.csv",
    index=False
)

overall_audit.to_csv(
    OUTPUT_DIR / "integrated_overall_audit.csv",
    index=False
)


# ============================================================
# FEATURE CATEGORY SUMMARY
# ============================================================

category_summary = (
    inventory
    .groupby(
        ["position_group", "feature_category"],
        dropna=False
    )
    .agg(
        feature_count=("column", "size"),
        average_missing_percentage=(
            "missing_percentage", "mean"
        )
    )
    .reset_index()
)

category_summary.to_csv(
    OUTPUT_DIR / "feature_category_summary.csv",
    index=False
)


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("INTEGRATED FEATURE AUDIT COMPLETE")
print("=" * 70)

print("\nOverall audit:")
print(overall_audit.to_string(index=False))

print("\nSeason summary:")
print(season_summary.to_string(index=False))

print("\nDrill panel audit:")
print(panel_audit.to_string(index=False))

print("\nFeature category summary:")
print(category_summary.to_string(index=False))

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nNo source data modified.")
