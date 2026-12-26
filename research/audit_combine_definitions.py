
import pandas as pd

players = pd.read_csv("players.csv")
combine = pd.read_csv("combine_results.csv")

df = players[
    ["nfl_id", "display_name", "draft_year", "nfl_position"]
].merge(
    combine,
    on=["nfl_id", "draft_year"],
    how="outer",
    validate="one_to_one",
    indicator=True
)

print("========== JOIN VALIDATION ==========")
print(df["_merge"].value_counts().to_string())

print("\n========== UNUSUAL POSITION MAPPINGS ==========")

unusual = df[
    (
        ((df["nfl_position"] == "TE") & (df["combine_position"] == "WR"))
        | ((df["nfl_position"] == "FB") & (df["combine_position"] == "TE"))
        | ((df["nfl_position"] == "RB") & (df["combine_position"] == "DB"))
        | (df["nfl_position"].isin(["ILB", "MLB"])
           & (df["combine_position"] == "DB"))
    )
]

print(
    unusual[
        ["nfl_id", "display_name", "draft_year",
         "nfl_position", "combine_position"]
    ].to_string(index=False)
)

print("\n========== ALL POSITION PAIRINGS ==========")
print(
    pd.crosstab(
        df["nfl_position"],
        df["combine_position"],
        dropna=False
    ).to_string()
)

score_cols = [
    "ngs_athleticism_score",
    "ngs_college_production_score",
    "ngs_final_score",
]

print("\n========== MISSING NGS SCORES ==========")
for col in score_cols:
    missing = df[df[col].isna()]
    print(f"\n{col}: {len(missing)} missing")
    if not missing.empty:
        print(
            missing[
                ["nfl_id", "display_name", "draft_year",
                 "nfl_position", "combine_position"]
            ].to_string(index=False)
        )

print("\n========== SCORE SUMMARY BY COHORT ==========")
print(
    df.groupby("draft_year")[score_cols]
    .agg(["count", "min", "median", "max"])
    .to_string()
)

print("\n========== AUDIT COMPLETE ==========")
