import pandas as pd

players = pd.read_csv("players.csv")
combine = pd.read_csv("combine_results.csv")
plays = pd.read_csv("player_play.csv")

wr_ids = combine.loc[
    combine["combine_position"] == "WR", "nfl_id"
]

wr = plays[plays["nfl_id"].isin(wr_ids)].copy()

# Extract season from game_id
wr["season"] = wr["game_id"].astype(str).str[:4]

print("===== ROUTE DISTRIBUTION BY SEASON =====")

route_season = pd.crosstab(
    wr["route_ran"],
    wr["season"]
)

print(route_season)

print("\n===== ROUTE DISTRIBUTION BY SEASON (%) =====")

route_season_pct = pd.crosstab(
    wr["season"],
    wr["route_ran"],
    normalize="index"
) * 100

print(route_season_pct.round(2))

print("\n===== TARGETED ROWS BY ROUTE AND SEASON =====")

targeted = wr[wr["target"].astype(str).str.lower() == "true"]

target_route_season = pd.crosstab(
    targeted["route_ran"],
    targeted["season"]
)

print(target_route_season)

route_season.to_csv("wr_route_distribution_by_season.csv")
route_season_pct.to_csv("wr_route_distribution_by_season_pct.csv")
target_route_season.to_csv("wr_targeted_routes_by_season.csv")

print("\nAudit completed.")