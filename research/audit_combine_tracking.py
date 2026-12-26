import pandas as pd

d = pd.read_csv("combine_tracking.csv")

print("=== 1. COVERAGE BY DRAFT YEAR ===")
print(d.groupby("draft_year").agg(
    rows=("nfl_id", "size"),
    players=("nfl_id", "nunique"),
    events=("event_id", "nunique"),
    drills=("drill_name", "nunique"),
    drill_types=("drill_type", "nunique")
).to_string())

print("\n=== 2. ENTITY TYPES ===")
print(d["entity_type"].value_counts(dropna=False).to_string())

print("\n=== 3. DRILL TYPES ===")
print(d["drill_type"].value_counts(dropna=False).to_string())

print("\n=== 4. DRILL NAMES ===")
print(d.groupby(["drill_type", "drill_name"]).agg(
    rows=("nfl_id", "size"),
    players=("nfl_id", "nunique"),
    events=("event_id", "nunique")
).to_string())

print("\n=== 5. ATTEMPT COUNTS ===")
attempts = d.groupby(
    ["draft_year", "nfl_id", "drill_name", "attempt"],
    dropna=False
).size()
print("Unique player-drill-attempt combinations:", len(attempts))
print("Observations per attempt:")
print(attempts.describe().to_string())
print("Attempts per player/drill:")
print(d.groupby(["draft_year", "nfl_id", "drill_name"])["attempt"]
      .nunique().describe().to_string())

print("\n=== 6. DUPLICATE OBSERVATION CHECK ===")
key = ["event_id", "nfl_id", "time"]
print("Duplicate event-player-time rows:", d.duplicated(key).sum())

print("\n=== 7. NUMERIC RANGES ===")
for c in ["x", "y", "s", "a", "dis", "dir"]:
    print(f"\n{c}:")
    print(d[c].describe(percentiles=[.01, .50, .99]).to_string())

print("\n=== 8. TIME INTERVALS ===")
d["time"] = pd.to_datetime(d["time"], errors="coerce")
print("Unparseable timestamps:", d["time"].isna().sum())
d = d.sort_values(["event_id", "nfl_id", "time"])
dt = d.groupby(["event_id", "nfl_id"])["time"].diff().dt.total_seconds()
print("Time difference (seconds):")
print(dt.describe().to_string())
print("Intervals not equal to 0.1 seconds (tolerance 0.001):",
      ((dt.dropna() - 0.1).abs() > 0.001).sum())

print("\n=== 9. PLAYER ID LINKAGE ===")
players = pd.read_csv("players.csv", usecols=["nfl_id", "draft_year"])
p = players.drop_duplicates("nfl_id").set_index("nfl_id")["draft_year"]
unknown = ~d["nfl_id"].isin(p.index)
print("Tracking rows with unknown player IDs:", unknown.sum())
print("Tracking rows with draft-year mismatch:",
      (d["draft_year"] != d["nfl_id"].map(p)).sum())

print("\n=== AUDIT COMPLETE ===")
