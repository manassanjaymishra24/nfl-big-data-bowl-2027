
import pandas as pd

combine = pd.read_csv("combine_results.csv")
plays = pd.read_csv("player_play.csv")

wr_ids = combine.loc[
    combine["combine_position"] == "WR", "nfl_id"
]

wr = plays[plays["nfl_id"].isin(wr_ids)].copy()

print("Total WR rows:", len(wr))

# 1. Route field missingness
print("\n===== ROUTE FIELD COVERAGE =====")
print("Non-missing:", wr["route_ran"].notna().sum())
print("Missing:", wr["route_ran"].isna().sum())

# 2. Route assignments against target status
print("\n===== ROUTE MISSINGNESS BY TARGET STATUS =====")

print(
    pd.crosstab(
        wr["target"],
        wr["route_ran"].isna(),
        margins=True
    )
)

# 3. Route assignments against pass result
print("\n===== ROUTE BY PASS RESULT =====")

print(
    pd.crosstab(
        wr["pass_result"],
        wr["route_ran"].isna(),
        margins=True
    )
)

# 4. Route assignments against lined-up position
print("\n===== ROUTE MISSINGNESS BY LINED-UP POSITION =====")

print(
    wr.groupby("lined_up_position")["route_ran"]
    .agg(
        total="size",
        missing=lambda x: x.isna().sum(),
        populated=lambda x: x.notna().sum()
    )
    .sort_values("total", ascending=False)
)

# 5. Route assignments against play description
print("\n===== ROUTE MISSINGNESS BY PASS RESULT AND TARGET =====")

print(
    wr.groupby(["target", "pass_result"], dropna=False)
    ["route_ran"]
    .agg(
        total="size",
        missing=lambda x: x.isna().sum(),
        populated=lambda x: x.notna().sum()
    )
)

print("\nAudit completed.")
