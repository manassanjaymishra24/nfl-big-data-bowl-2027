
import pandas as pd

players = pd.read_csv("players.csv")
career = pd.read_csv("player_career_successes.csv")

df = players.merge(career, on="nfl_id", validate="one_to_one")

snap_cols = [
    "career_offensive_snaps",
    "career_defensive_snaps",
    "career_special_teams_snaps"
]

df["total_snaps"] = df[snap_cols].sum(axis=1)

df["zero_active_games"] = df["career_games_active"] == 0
df["zero_total_snaps"] = df["total_snaps"] == 0

print("\n===== ZERO PARTICIPATION CROSS-CHECK =====")

print(pd.crosstab(
    df["zero_active_games"],
    df["zero_total_snaps"],
    rownames=["Zero active games"],
    colnames=["Zero total snaps"]
))

print("\n===== PLAYERS WITH ZERO SNAPS BUT ACTIVE GAMES =====")

cols = [
    "display_name",
    "draft_year",
    "nfl_position",
    "career_games_active",
    "career_games_started"
]

print(
    df[
        (df["zero_total_snaps"]) &
        (~df["zero_active_games"])
    ][cols].to_string(index=False)
)

print("\n===== PLAYERS WITH ZERO ACTIVE GAMES BUT NONZERO SNAPS =====")

print(
    df[
        (df["zero_active_games"]) &
        (~df["zero_total_snaps"])
    ][cols + snap_cols].to_string(index=False)
)
