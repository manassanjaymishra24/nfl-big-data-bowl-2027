import pandas as pd

d = pd.read_csv("combine_tracking.csv")
key = ["event_id", "nfl_id", "time"]

print("=== DUPLICATES BY ENTITY TYPE ===")
for entity, g in d.groupby("entity_type"):
    print(f"\n{entity}: rows={len(g):,}")
    print("Duplicate event-ID-time keys:", g.duplicated(key).sum())
    print("Unique event-player-time keys:", g[key].drop_duplicates().shape[0])

print("\n=== DUPLICATE EXAMPLES ===")
dups = d[d.duplicated(key, keep=False)].sort_values(key)
print(dups.head(12).to_string(index=False))

print("\n=== EXTREME MEASUREMENTS: PLAYER ROWS ===")
p = d[d["entity_type"] == "PLAYER"].copy()

for col in ["dis", "a", "s"]:
    print(f"\nTop 10 values of {col}:")
    cols = [
        "draft_year", "event_id", "nfl_id", "time",
        "drill_type", "drill_name", "attempt",
        "x", "y", "s", "a", "dis", "dir"
    ]
    print(p.nlargest(10, col)[cols].to_string(index=False))

print("\n=== PLAYER TIMESTAMP INTERVALS ===")
p["time"] = pd.to_datetime(p["time"], errors="coerce")
p = p.sort_values(["event_id", "nfl_id", "time"])
dt = p.groupby(["event_id", "nfl_id"])["time"].diff().dt.total_seconds()

print(dt.describe().to_string())
print("Zero-second intervals:", (dt == 0).sum())
print("Intervals outside 0.1s ± 0.001s:",
      ((dt.dropna() - 0.1).abs() > 0.001).sum())

print("\n=== AUDIT COMPLETE ===")
