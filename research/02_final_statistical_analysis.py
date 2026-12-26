from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent
DATA = BASE / "integrated_player_performance"
OUT = BASE / "final_statistical_analysis"
OUT.mkdir(exist_ok=True)

FILES = {
    "WR_TE": "wr_te_player_season_integrated.csv",
    "DB": "db_player_season_integrated.csv",
    "DL": "dl_player_season_integrated.csv",
    "OL": "ol_player_season_integrated.csv",
}
OUTCOMES = {
    "WR_TE": {
        "receiving_yards_rate": ("total_recorded_rec_yards", "player_play_records"),
        "yac_rate": ("total_recorded_yac", "player_play_records"),
    },
    "DB": {
        "sack_rate": ("sack_sum", "player_play_records"),
        "tackle_rate": ("tackle_positive_records", "player_play_records"),
        "quick_pressure_rate": ("quick_pressure_true_records", "player_play_records"),
        "unblocked_pressure_rate": ("unblocked_pressure_true_records", "player_play_records"),
    },
    "DL": {
        "sack_rate": ("sack_sum", "player_play_records"),
        "tackle_rate": ("tackle_positive_records", "player_play_records"),
        "quick_pressure_rate": ("quick_pressure_true_records", "player_play_records"),
        "unblocked_pressure_rate": ("unblocked_pressure_true_records", "player_play_records"),
    },
    "OL": {
        "pressure_allowed_rate": ("pressure_allowed_true_records", "player_play_records"),
        "sack_allowed_rate": ("sack_allowed_sum", "player_play_records"),
    },
}
PREDICTORS = [
    "combine_ten_yd_split", "combine_forty", "combine_broad_jump",
    "combine_vertical", "combine_short_shuttle", "combine_combine_weight",
    "combine_combine_height", "combine_arm_length", "combine_wing_span",
    "combine_ngs_athleticism_score", "combine_ngs_college_production_score",
    "combine_ngs_final_score",
]
MIN_N = 35

def pool(df, pos):
    df = df.copy()
    df["nfl_id"] = df["nfl_id"].astype(str)
    output = []
    for pid, g in df.groupby("nfl_id"):
        r = {"nfl_id": pid, "seasons_observed": g.season.nunique()}
        if "nfl_position" in g:
            labels = g.nfl_position.dropna().astype(str).unique()
            r["nfl_position"] = labels[0] if len(labels) == 1 else np.nan
        exposure = pd.to_numeric(g.player_play_records, errors="coerce").sum(min_count=1)
        r["player_play_records_total"] = exposure
        for p in PREDICTORS:
            if p in g:
                vals = pd.to_numeric(g[p], errors="coerce").dropna().unique()
                r[p] = vals[0] if len(vals) == 1 else np.nan
        for name, (num_col, den_col) in OUTCOMES[pos].items():
            if num_col not in g:
                continue
            num = pd.to_numeric(g[num_col], errors="coerce").sum(min_count=1)
            den = pd.to_numeric(g[den_col], errors="coerce").sum(min_count=1)
            r[name] = num / den * 100 if pd.notna(num) and pd.notna(den) and den > 0 else np.nan
            r[name + "_raw_total"] = num
        output.append(r)
    return pd.DataFrame(output)

models, pooled_all = [], []
for pos, filename in FILES.items():
    path = DATA / filename
    if not path.exists():
        raise FileNotFoundError(path)
    players = pool(pd.read_csv(path), pos)
    players["position_group"] = pos
    pooled_all.append(players)
    for outcome in OUTCOMES[pos]:
        if outcome not in players:
            print(f"SKIP {pos}/{outcome}: missing outcome")
            continue
        for predictor in PREDICTORS:
            if predictor not in players:
                continue
            controls = [c for c in ["combine_combine_weight", "combine_combine_height"] if c in players and c != predictor]
            use = [outcome, predictor] + controls
            if pos == "DL" and "nfl_position" in players:
                dummies = pd.get_dummies(players.nfl_position, prefix="pos", drop_first=True, dtype=float)
                work = pd.concat([players[use], dummies], axis=1)
            else:
                work = players[use].copy()
            work = work.replace([np.inf, -np.inf], np.nan).dropna()
            if len(work) < MIN_N or work[predictor].nunique() < 2 or work[outcome].nunique() < 2:
                continue
            for c in [predictor] + controls:
                sd = work[c].std(ddof=0)
                if sd > 0:
                    work[c] = (work[c] - work[c].mean()) / sd
            X = sm.add_constant(work.drop(columns=[outcome])).astype(float)
            y = work[outcome].astype(float)
            try:
                fit = sm.OLS(y, X).fit(cov_type="HC3")
                ci = fit.conf_int().loc[predictor]
                models.append({
                    "position_group": pos, "outcome": outcome, "predictor": predictor,
                    "n": len(work), "beta_standardized": fit.params[predictor],
                    "robust_se": fit.bse[predictor], "p_value": fit.pvalues[predictor],
                    "ci95_low": ci.iloc[0], "ci95_high": ci.iloc[1],
                    "r_squared": fit.rsquared,
                    "controls": ", ".join(controls + (["nfl_position fixed effects"] if pos == "DL" else []))
                })
            except Exception as e:
                print(f"Skipped {pos}/{outcome}/{predictor}: {e}")

result = pd.DataFrame(models)
pooled = pd.concat(pooled_all, ignore_index=True)
pooled.to_csv(OUT / "pooled_player_analysis_dataset.csv", index=False)
if not result.empty:
    result["p_value_fdr_bh"] = multipletests(result.p_value.fillna(1), method="fdr_bh")[1]
    result["significant_after_fdr_0_05"] = result.p_value_fdr_bh < 0.05
    result = result.sort_values("p_value_fdr_bh")
result.to_csv(OUT / "final_adjusted_models.csv", index=False)
print("FINAL STATISTICAL ANALYSIS COMPLETE")
print(f"Player rows: {len(pooled)} | Models fitted: {len(result)}")
if not result.empty:
    print(result.head(30).round(4).to_string(index=False))
print(f"Output: {OUT.resolve()}")
print("Exploratory observational models only; player-play records are not verified snap counts.")
