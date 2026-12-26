import pandas as pd

d = pd.read_csv("combine_tracking.csv")
d = d[d["entity_type"] == "PLAYER"].copy()

print("=== PLAYER COVERAGE BY YEAR AND DRILL TYPE ===")
coverage = d.groupby(["draft_year", "drill_type"]).agg(
    players=("nfl_id", "nunique"),
    events=("event_id", "nunique"),
    observations=("nfl_id", "size")
).reset_index()

print(coverage.to_string(index=False))

print("\n=== ATTEMPT COUNTS BY YEAR AND DRILL TYPE ===")
attempts = d.groupby(
    ["draft_year", "drill_type", "nfl_id", "drill_name", "attempt"]
).size().reset_index(name="frames")

summary = attempts.groupby(["draft_year", "drill_type"]).agg(
    player_drill_attempts=("attempt", "size"),
    median_frames_per_attempt=("frames", "median"),
    min_frames=("frames", "min"),
    max_frames=("frames", "max")
).reset_index()

print(summary.to_string(index=False))

print("\n=== DRILL NAME VARIANTS ===")
names = d.groupby(["drill_type", "drill_name", "draft_year"]).agg(
    players=("nfl_id", "nunique"),
    attempts=("attempt", "nunique")
).reset_index()

print(names.to_string(index=False))

print("\n=== AUDIT COMPLETE ===")
