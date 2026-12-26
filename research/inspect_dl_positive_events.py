
import pandas as pd

combine = pd.read_csv("combine_results.csv")
plays = pd.read_csv("player_play.csv")
games = pd.read_csv("games.csv")

dl_ids = combine.loc[
    combine["combine_position"] == "DL", "nfl_id"
]

dl = plays[plays["nfl_id"].isin(dl_ids)].copy()

dl = dl.merge(
    games[["game_id", "season"]],
    on="game_id",
    how="left",
    validate="many_to_one"
)

# 1. Sack records
print("\n===== POSITIVE SACK RECORDS =====")
print(dl["sack"].value_counts(dropna=False))

sacks = dl[dl["sack"].fillna(0) > 0]

print("\nSack records:", len(sacks))
print("\nSacks by season:")
print(sacks.groupby("season").size())

print("\nSack records by lined-up position:")
print(sacks["lined_up_position"].value_counts(dropna=False))

print("\nSack combinations:")
print(
    sacks.groupby(
        ["blitzing", "unblocked_pressure", "sack"],
        dropna=False
    ).size()
)

# 2. Positive pressure records
print("\n===== POSITIVE UNBLOCKED PRESSURE =====")
pressure = dl[dl["unblocked_pressure"] == True]

print("Positive pressure records:", len(pressure))
print("\nBy season:")
print(pressure.groupby("season").size())

print("\nBy lined-up position:")
print(pressure["lined_up_position"].value_counts(dropna=False))

print("\nPressure and sack combinations:")
print(
    dl.groupby(
        ["unblocked_pressure", "sack"],
        dropna=False
    ).size()
)

# 3. Tackle-related events
print("\n===== TACKLE EVENTS =====")
print(
    dl.groupby(
        ["tackle", "tackle_for_loss", "caused_forced_fumble"],
        dropna=False
    ).size().to_string()
)

# 4. Time to pressure
print("\n===== TIME TO PRESSURE =====")
print(dl["time_to_pressure"].describe())

print("\nQuick pressure distribution:")
print(dl["quick_pressure"].value_counts(dropna=False))

# 5. Save positive events for inspection
positive_events = dl[
    (dl["sack"].fillna(0) > 0) |
    (dl["unblocked_pressure"] == True) |
    (dl["tackle_for_loss"] == True) |
    (dl["caused_forced_fumble"] == True)
].copy()

positive_events.to_csv(
    "dl_positive_defensive_events.csv",
    index=False
)

print("\nSaved dl_positive_defensive_events.csv")
