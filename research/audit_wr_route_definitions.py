
import pandas as pd

plays = pd.read_csv("player_play.csv")
combine = pd.read_csv("combine_results.csv")

wr_ids = combine.loc[
    combine["combine_position"] == "WR",
    "nfl_id"
]

df = plays[plays["nfl_id"].isin(wr_ids)].copy()

target = (
    df["target"].astype("string").str.lower().str.strip()
)

df["is_targeted"] = target.isin(
    ["true", "1", "yes", "y"]
)

# 1. Pass-result distribution
print("\n===== PASS RESULT BY TARGET STATUS =====")

print(pd.crosstab(
    df["is_targeted"],
    df["pass_result"],
    dropna=False
).to_string())

# 2. Route field distribution
print("\n===== ROUTE FIELD COVERAGE =====")

print("Non-missing:", df["route_ran"].notna().sum())
print("Missing:", df["route_ran"].isna().sum())
print("Unique non-missing values:", df["route_ran"].nunique())

print("\n===== MOST COMMON ROUTE VALUES =====")

print(
    df["route_ran"]
    .value_counts(dropna=False)
    .head(30)
    .to_string()
)

# 3. Route values by target status
print("\n===== ROUTE VALUES BY TARGET STATUS =====")

for status, group in df.groupby("is_targeted"):
    print(f"\nTargeted = {status}")
    print("Rows:", len(group))
    print("Unique route values:", group["route_ran"].nunique())
    print("Missing routes:", group["route_ran"].isna().sum())

    print(
        group["route_ran"]
        .value_counts(dropna=False)
        .head(15)
        .to_string()
    )

# 4. Save route distribution
route_summary = (
    df.groupby(["is_targeted", "route_ran"], dropna=False)
    .size()
    .reset_index(name="rows")
)

route_summary.to_csv(
    "wr_route_value_distribution.csv",
    index=False
)

print("\nAudit completed.")
