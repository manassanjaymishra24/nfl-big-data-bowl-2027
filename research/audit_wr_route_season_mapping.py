import pandas as pd

players = pd.read_csv("players.csv")
combine = pd.read_csv("combine_results.csv")
plays = pd.read_csv("player_play.csv")
games = pd.read_csv("games.csv")

wr_ids = combine.loc[
    combine["combine_position"] == "WR", "nfl_id"
]

wr = plays[plays["nfl_id"].isin(wr_ids)].copy()

# Map game_id to the official season in games.csv
wr = wr.merge(
    games[["game_id", "season"]],
    on="game_id",
    how="left",
    validate="many_to_one"
)

print("===== SEASON MAPPING AUDIT =====")

print("Missing season mappings:", wr["season"].isna().sum())

print("\nActual NFL seasons:")
print(wr["season"].value_counts().sort_index())

print("\n===== CALENDAR YEAR VS NFL SEASON =====")

wr["calendar_year"] = (
    wr["game_id"].astype(str).str[:4].astype(int)
)

print(
    pd.crosstab(
        wr["calendar_year"],
        wr["season"]
    )
)

print("\n===== ROUTE DISTRIBUTION BY ACTUAL SEASON =====")

route_season = pd.crosstab(
    wr["route_ran"],
    wr["season"]
)

print(route_season)

print("\n===== ROUTE DISTRIBUTION (%) =====")

route_pct = pd.crosstab(
    wr["season"],
    wr["route_ran"],
    normalize="index"
) * 100

print(route_pct.round(2))

route_season.to_csv(
    "wr_route_distribution_actual_season.csv"
)

route_pct.to_csv(
    "wr_route_distribution_actual_season_pct.csv"
)

print("\nAudit completed.")