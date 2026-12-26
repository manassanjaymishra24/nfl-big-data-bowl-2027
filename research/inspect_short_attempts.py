
import pandas as pd

FILE = "combine_tracking.csv"

targets = [
    (2024, 57347, "SHORT_SHUTTLE", 2),
    (2025, 58424, "SHORT_SHUTTLE", 2),
    (2024, 57337, "THREE_CONE_DRILL", 1),
]

columns = [
    "draft_year", "event_id", "nfl_id", "entity_type",
    "time", "drill_type", "drill_name", "attempt",
    "x", "y", "s", "a", "dis", "dir"
]

for year, player, drill, attempt in targets:
    print("\n" + "=" * 90)
    print(
        f"YEAR={year} | PLAYER={player} | "
        f"DRILL={drill} | ATTEMPT={attempt}"
    )

    chunks = []

    for chunk in pd.read_csv(
        FILE,
        usecols=columns,
        chunksize=100_000
    ):
        mask = (
            (chunk["draft_year"] == year)
            & (chunk["nfl_id"] == player)
            & (chunk["entity_type"] == "PLAYER")
            & (chunk["drill_type"] == drill)
            & (chunk["attempt"] == attempt)
        )

        if mask.any():
            chunks.append(chunk.loc[mask])

    if not chunks:
        print("No matching player observations found.")
        continue

    result = pd.concat(chunks).sort_values(
        ["event_id", "time"]
    )

    for event_id, group in result.groupby("event_id"):
        group = group.sort_values("time")
        times = pd.to_datetime(group["time"])

        print(f"\nEvent: {event_id}")
        print(f"Frames: {len(group)}")
        print(f"Start: {times.iloc[0]}")
        print(f"End:   {times.iloc[-1]}")
        print(f"Duration: {(times.iloc[-1] - times.iloc[0]).total_seconds():.2f}s")
        print("\nFirst 5 frames:")
        print(group[["time", "x", "y", "s", "a", "dis", "dir"]].head(5).to_string(index=False))
        print("\nLast 5 frames:")
        print(group[["time", "x", "y", "s", "a", "dis", "dir"]].tail(5).to_string(index=False))
