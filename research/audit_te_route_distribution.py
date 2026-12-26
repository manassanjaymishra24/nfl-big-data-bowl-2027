
import pandas as pd

combine = pd.read_csv("combine_results.csv")
plays = pd.read_csv("player_play.csv")
games = pd.read_csv("games.csv")

# Identify Combine TE players
te_ids = combine.loc[
    combine["combine_position"] == "TE", "nfl_id"
]

te = plays[plays["nfl_id"].isin(te_ids)].copy()

# Map actual NFL season
te = te.merge(
    games[["game_id", "season"]],
    on="game_id",
    how="left",
    validate="many_to_one"
)

te["target_bool"] = (
    te["target"].astype(str).str.lower() == "true"
)

print("===== ROUTE DISTRIBUTION =====")
print(te["route_ran"].value_counts(dropna=False))

print("\n===== ROUTE DISTRIBUTION BY SEASON =====")

print(
    pd.crosstab(
        te["route_ran"],
        te["season"]
    )
)

print("\n===== ROUTE DISTRIBUTION BY SEASON (%) =====")

print(
    (
        pd.crosstab(
            te["season"],
            te["route_ran"],
            normalize="index"
        ) * 100
    ).round(2)
)

print("\n===== ROUTE BY LINED-UP POSITION =====")

print(
    pd.crosstab(
        te["lined_up_position"],
        te["route_ran"]
    )
)

print("\n===== TARGETED ROUTES =====")

print(
    pd.crosstab(
        te["route_ran"],
        te["target_bool"]
    )
)

# Save outputs
te.to_csv("te_route_audit_data.csv", index=False)

print("\nAudit completed.")
