import pandas as pd

d = pd.read_csv("combine_tracking.csv")
d = d[d["entity_type"] == "PLAYER"].copy()

keys = ["draft_year", "nfl_id", "drill_name", "attempt"]
attempts = d.groupby(keys).agg(
    frames=("time", "size"),
    events=("event_id", "nunique"),
    first_time=("time", "min"),
    last_time=("time", "max"),
    drill_type=("drill_type", "first")
).reset_index()

print("=== SHORTEST ATTEMPTS BY DRILL TYPE ===")
for drill, g in attempts.groupby("drill_type"):
    print(f"\n--- {drill} ---")
    print(g.nsmallest(5, "frames").to_string(index=False))

print("\n=== ATTEMPTS WITH MULTIPLE EVENT IDS ===")
multi = attempts[attempts["events"] > 1]
print("Count:", len(multi))
print(multi.head(30).to_string(index=False))

print("\n=== ATTEMPT FRAME-COUNT SUMMARY BY YEAR ===")
print(attempts.groupby(["draft_year", "drill_type"])["frames"]
      .agg(["count", "median", "min", "max"]).to_string())

print("\n=== AUDIT COMPLETE ===")
