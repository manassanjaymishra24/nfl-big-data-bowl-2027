import pandas as pd

d = pd.read_csv("combine_tracking.csv")
d = d[d["entity_type"] == "PLAYER"].copy()

keys = ["draft_year", "nfl_id", "drill_name", "attempt"]
event_counts = d.groupby(keys)["event_id"].nunique()
multi_keys = event_counts[event_counts > 1].index

print("=== MULTI-EVENT ATTEMPTS: EVENT-LEVEL BREAKDOWN ===")
for key in multi_keys:
    mask = pd.Series(True, index=d.index)
    for col, val in zip(keys, key):
        mask &= d[col].eq(val)

    g = d.loc[mask].copy()
    print(f"\nGroup: {key}")
    print(g.groupby("event_id").agg(
        frames=("time", "size"),
        first_time=("time", "min"),
        last_time=("time", "max"),
        first_x=("x", "first"),
        last_x=("x", "last"),
        first_y=("y", "first"),
        last_y=("y", "last")
    ).to_string())

print("\n=== VERY SHORT ATTEMPTS (12 FRAMES OR FEWER) ===")
short = d.groupby(
    ["draft_year", "nfl_id", "drill_type", "drill_name", "attempt", "event_id"]
).size().reset_index(name="frames")

print(short[short["frames"] <= 12].sort_values(
    ["drill_type", "frames"]
).to_string(index=False))

print("\n=== AUDIT COMPLETE ===")
