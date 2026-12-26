import pandas as pd

d = pd.read_csv("combine_tracking.csv")

print("=== EXTREME VALUES BY ENTITY ===")
for entity, g in d.groupby("entity_type"):
    print(f"\n--- {entity} ({len(g):,} rows) ---")
    for col in ["s", "a", "dis"]:
        i = g[col].idxmax()
        print(f"\nMaximum {col}: {g.loc[i, col]}")
        print(g.loc[i, [
            "draft_year", "event_id", "nfl_id", "time",
            "drill_type", "drill_name", "attempt",
            "x", "y", "s", "a", "dis", "dir"
        ]].to_string())

print("\n=== PLAYER MEASUREMENT RANGES BY DRILL TYPE ===")
p = d[d["entity_type"] == "PLAYER"]
print(p.groupby("drill_type")[["s", "a", "dis"]]
      .agg(["min", "median", "max"]).round(3).to_string())

print("\n=== AUDIT COMPLETE ===")
