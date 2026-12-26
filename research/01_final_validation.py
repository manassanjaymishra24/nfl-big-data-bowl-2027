from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path(__file__).resolve().parent
DATA = BASE / "integrated_player_performance"
OUT = BASE / "final_validation"
OUT.mkdir(exist_ok=True)

FILES = {
    "WR_TE": "wr_te_player_season_integrated.csv",
    "DB": "db_player_season_integrated.csv",
    "DL": "dl_player_season_integrated.csv",
    "OL": "ol_player_season_integrated.csv",
}
required = {"nfl_id", "season", "player_play_records"}
summary, issues, columns = [], [], []

for pos, filename in FILES.items():
    path = DATA / filename
    if not path.exists():
        issues.append([pos, "MISSING_FILE", str(path)])
        continue
    df = pd.read_csv(path)
    missing = sorted(required - set(df.columns))
    if missing:
        issues.append([pos, "MISSING_COLUMNS", ", ".join(missing)])
        continue
    df["nfl_id"] = df["nfl_id"].astype(str)
    dup = int(df.duplicated(["nfl_id", "season"]).sum())
    exposure = pd.to_numeric(df["player_play_records"], errors="coerce")
    if dup:
        issues.append([pos, "DUPLICATE_PLAYER_SEASON", str(dup)])
    if (exposure < 0).any():
        issues.append([pos, "NEGATIVE_EXPOSURE", str(int((exposure < 0).sum()))])
    for c in df.columns:
        columns.append({
            "position_group": pos, "column": c, "dtype": str(df[c].dtype),
            "missing": int(df[c].isna().sum()), "unique": int(df[c].nunique(dropna=True))
        })
    for c in [x for x in df.columns if x.startswith("combine_")]:
        if pd.api.types.is_numeric_dtype(df[c]):
            nbad = int((df.groupby("nfl_id")[c].nunique(dropna=True) > 1).sum())
            if nbad:
                issues.append([pos, "INCONSISTENT_COMBINE_VALUE", f"{c}: {nbad} players"])
    summary.append({
        "position_group": pos, "rows": len(df), "unique_players": df.nfl_id.nunique(),
        "seasons": ",".join(map(str, sorted(df.season.dropna().unique()))),
        "duplicate_player_season_keys": dup,
        "combine_predictors": sum(c.startswith("combine_") for c in df.columns),
        "missing_exposure": int(exposure.isna().sum()),
        "zero_exposure": int((exposure == 0).sum())
    })

pd.DataFrame(summary).to_csv(OUT / "dataset_summary.csv", index=False)
pd.DataFrame(columns).to_csv(OUT / "column_inventory.csv", index=False)
pd.DataFrame(issues, columns=["position", "issue", "detail"]).to_csv(OUT / "validation_issues.csv", index=False)
print("FINAL VALIDATION COMPLETE")
print(pd.DataFrame(summary).to_string(index=False))
print(f"Issues: {len(issues)}")
if issues:
    print(pd.DataFrame(issues, columns=["position", "issue", "detail"]).to_string(index=False))
print(f"Output: {OUT.resolve()}")
