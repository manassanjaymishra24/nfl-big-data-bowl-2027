
import pandas as pd

combine = pd.read_csv("combine_results.csv")
plays = pd.read_csv("player_play.csv")

# Get Combine WR players
wr_ids = combine.loc[
    combine["combine_position"] == "WR", "nfl_id"
]

# Filter WR player-play records
wr = plays[plays["nfl_id"].isin(wr_ids)].copy()

print("Total WR rows:", len(wr))

# Number of WRs appearing in each play
receivers_per_play = (
    wr.groupby(["game_id", "play_id"])
    .agg(
        wr_count=("nfl_id", "nunique"),
        unique_routes=("route_ran", "nunique")
    )
    .reset_index()
)

print("\n===== WR COUNT PER PLAY =====")
print(receivers_per_play["wr_count"].value_counts().sort_index())

print("\n===== UNIQUE ROUTES PER PLAY =====")
print(receivers_per_play["unique_routes"].value_counts().sort_index())

# Plays with multiple WRs
multiple_wr = receivers_per_play[
    receivers_per_play["wr_count"] > 1
]

print("\nPlays with multiple WRs:", len(multiple_wr))

# Multiple WRs but same route label
same_route = multiple_wr[
    multiple_wr["unique_routes"] == 1
]

print("Multiple WRs with same route label:", len(same_route))

# Multiple WRs with different route labels
different_routes = multiple_wr[
    multiple_wr["unique_routes"] > 1
]

print("Multiple WRs with different route labels:", len(different_routes))

# Save detailed records for inspection
wr_route_details = wr.merge(
    receivers_per_play,
    on=["game_id", "play_id"],
    how="left"
)

wr_route_details.to_csv(
    "wr_route_assignment_details.csv",
    index=False
)

multiple_wr.to_csv(
    "wr_multiple_receiver_plays.csv",
    index=False
)

print("\nAudit completed.")
