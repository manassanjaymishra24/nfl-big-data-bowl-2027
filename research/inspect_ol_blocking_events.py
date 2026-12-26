
import pandas as pd

combine = pd.read_csv("combine_results.csv")
plays = pd.read_csv("player_play.csv")
games = pd.read_csv("games.csv")

# Select Combine OL cohort
ol_ids = combine.loc[
    combine["combine_position"] == "OL", "nfl_id"
]

ol = plays[plays["nfl_id"].isin(ol_ids)].copy()

ol = ol.merge(
    games[["game_id", "season"]],
    on="game_id",
    how="left",
    validate="many_to_one"
)

# Fields to inspect
fields = [
    "pressure_allowed",
    "sack_allowed",
    "extended_sack_allowed",
    "pass_rushers_encountered",
    "peak_pressure_probability_allowed",
    "time_to_pressure_allowed"
]

print("===== FIELD VALUE DISTRIBUTIONS =====")

for col in fields:
    print(f"\n--- {col} ---")
    print(ol[col].value_counts(dropna=False).head(20))

    print("\nDescriptive statistics:")
    print(ol[col].describe())

# Field combinations
print("\n===== PRESSURE AND SACK RELATIONSHIPS =====")

print(
    pd.crosstab(
        ol["pressure_allowed"],
        ol["sack_allowed"],
        dropna=False
    )
)

print("\n===== EXTENDED SACK VS SACK ALLOWED =====")

print(
    pd.crosstab(
        ol["sack_allowed"],
        ol["extended_sack_allowed"],
        dropna=False
    )
)

# Position-wise distributions
print("\n===== POSITION-WISE BLOCKING METRICS =====")

for col in [
    "pressure_allowed",
    "sack_allowed",
    "extended_sack_allowed",
    "pass_rushers_encountered",
    "peak_pressure_probability_allowed"
]:
    print(f"\n--- {col} ---")

    print(
        ol.groupby("lined_up_position")[col]
        .agg(["count", "mean", "median", "min", "max"])
        .to_string()
    )

# Season-wise coverage
print("\n===== SEASON-WISE FIELD COVERAGE =====")

for col in fields:
    print(f"\n--- {col} ---")

    print(
        ol.groupby("season")[col]
        .agg(
            populated="count",
            total="size"
        )
        .assign(
            coverage=lambda x: (
                x["populated"] / x["total"] * 100
            ).round(2)
        )
    )

# Save records with any blocking metric populated
blocking_events = ol[
    ol[fields].notna().any(axis=1)
].copy()

blocking_events.to_csv(
    "ol_blocking_event_details.csv",
    index=False
)

print("\nSaved ol_blocking_event_details.csv")
print("\nInspection completed.")
