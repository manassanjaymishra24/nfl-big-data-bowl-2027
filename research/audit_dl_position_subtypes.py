
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent
INPUT = BASE / "integrated_player_performance" / "dl_player_season_integrated.csv"
OUTPUT = BASE / "dl_position_subtype_audit"
OUTPUT.mkdir(exist_ok=True)

df = pd.read_csv(INPUT)
df["nfl_id"] = df["nfl_id"].astype(str)

print("=" * 70)
print("DEFENSIVE LINE POSITION SUBTYPE AUDIT")
print("=" * 70)

print(f"\nRows: {len(df)}")
print(f"Unique players: {df['nfl_id'].nunique()}")
print(f"Seasons: {sorted(df['season'].dropna().unique())}")

# Find possible position-related columns.
position_columns = [
    col for col in df.columns
    if "position" in col.lower()
]

print("\nPOSITION-RELATED COLUMNS:")
for col in position_columns:
    print(f"  {col}")

# Inspect exact labels and counts.
for col in position_columns:
    print(f"\n{'=' * 60}")
    print(f"FIELD: {col}")
    print("=" * 60)

    print("\nPlayer-season row counts:")
    print(
        df[col].fillna("<MISSING>")
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nUnique player counts:")
    player_counts = (
        df.groupby(col, dropna=False)["nfl_id"]
        .nunique()
        .sort_values(ascending=False)
    )
    print(player_counts.to_string())

    print("\nSeason x position counts:")
    season_table = pd.crosstab(
        df["season"],
        df[col].fillna("<MISSING>")
    )
    print(season_table.to_string())

    season_table.to_csv(
        OUTPUT / f"{col}_season_counts.csv"
    )

# Check whether each player has consistent position labels.
consistency_rows = []

for col in position_columns:
    player_positions = (
        df.groupby("nfl_id")[col]
        .agg(
            unique_position_count=lambda x: x.dropna().nunique(),
            observed_labels=lambda x: " | ".join(
                sorted(x.dropna().astype(str).unique())
            ),
        )
        .reset_index()
    )

    player_positions.insert(0, "position_field", col)

    consistency_rows.append(player_positions)

    inconsistent = player_positions[
        player_positions["unique_position_count"] > 1
    ]

    print(f"\n{col}: players with multiple labels = {len(inconsistent)}")

    if not inconsistent.empty:
        print(inconsistent.head(20).to_string(index=False))

if consistency_rows:
    consistency = pd.concat(
        consistency_rows,
        ignore_index=True
    )
    consistency.to_csv(
        OUTPUT / "player_position_consistency.csv",
        index=False,
    )

# Export a compact inventory of unique labels.
label_rows = []

for col in position_columns:
    for label, group in df.groupby(col, dropna=False):
        label_rows.append({
            "position_field": col,
            "position_label": (
                "<MISSING>" if pd.isna(label) else str(label)
            ),
            "player_seasons": len(group),
            "unique_players": group["nfl_id"].nunique(),
            "seasons_present": ", ".join(
                sorted(group["season"].dropna().astype(str).unique())
            ),
        })

inventory = pd.DataFrame(label_rows)

inventory.to_csv(
    OUTPUT / "position_label_inventory.csv",
    index=False,
)

print("\nOUTPUT DIRECTORY:")
print(OUTPUT.resolve())

print("\nAUDIT RULES:")
print("- Original position labels are preserved.")
print("- No EDGE/interior mapping is assumed.")
print("- Multiple labels are flagged, not automatically corrected.")
print("- Player-season rows are not treated as independent players.")
