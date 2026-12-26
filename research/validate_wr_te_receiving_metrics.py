
import pandas as pd

combine = pd.read_csv("combine_results.csv")
plays = pd.read_csv("player_play.csv")
games = pd.read_csv("games.csv")

# Select WR and TE Combine cohorts
wr_ids = set(
    combine.loc[
        combine["combine_position"] == "WR", "nfl_id"
    ]
)

te_ids = set(
    combine.loc[
        combine["combine_position"] == "TE", "nfl_id"
    ]
)

cohorts = {
    "WR": wr_ids,
    "TE": te_ids
}

for position, player_ids in cohorts.items():

    df = plays[plays["nfl_id"].isin(player_ids)].copy()

    df = df.merge(
        games[["game_id", "season"]],
        on="game_id",
        how="left",
        validate="many_to_one"
    )

    print(f"\n{'=' * 50}")
    print(f"{position} RECEIVING VALIDATION")
    print(f"{'=' * 50}")

    print("\n===== TARGET AND PASS RESULT =====")
    print(
        pd.crosstab(
            df["target"],
            df["pass_result"],
            dropna=False
        )
    )

    print("\n===== TARGETED RECORDS BY PASS RESULT =====")

    targeted = df[df["target"] == True]

    print(
        targeted.groupby("pass_result", dropna=False).agg(
            records=("nfl_id", "size"),
            players=("nfl_id", "nunique"),
            rec_yards_populated=("rec_yards", "count"),
            yac_populated=("yards_after_catch", "count"),
            routes_populated=("route_ran", "count")
        )
    )

    print("\n===== RECEIVING YARD COVERAGE =====")

    print(
        df.groupby(["season", "pass_result"], dropna=False)
        .agg(
            records=("nfl_id", "size"),
            rec_yards_populated=("rec_yards", "count"),
            yac_populated=("yards_after_catch", "count")
        ).to_string()
    )

    print("\n===== ROUTE DISTRIBUTION BY TARGET STATUS =====")

    print(
        pd.crosstab(
            df["route_ran"],
            df["target"],
            dropna=False
        ).to_string()
    )

    print("\n===== NEGATIVE RECEIVING OUTCOMES =====")

    print(
        df.loc[
            df["rec_yards"] < 0,
            ["nfl_id", "season", "pass_result",
             "target", "rec_yards", "yards_after_catch"]
        ].to_string(index=False)
    )

    print("\n===== DUPLICATE PLAYER-PLAY CHECK =====")

    print(
        "Duplicate player-play keys:",
        df.duplicated(
            subset=["game_id", "play_id", "nfl_id"]
        ).sum()
    )

print("\nValidation completed.")
