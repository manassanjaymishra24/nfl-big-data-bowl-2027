from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
ANALYSIS = BASE / "final_statistical_analysis"
OUT = BASE / "final_project_results"
OUT.mkdir(exist_ok=True)

mp = ANALYSIS / "final_adjusted_models.csv"
pp = ANALYSIS / "pooled_player_analysis_dataset.csv"
if not mp.exists() or not pp.exists():
    raise FileNotFoundError("Run 02_final_statistical_analysis.py first.")

models = pd.read_csv(mp)
players = pd.read_csv(pp)

lines = [
    "# NFL Player Performance and Development: Final Research Results",
    "",
    "## Research objective",
    "Examine descriptive relationships between pre-draft combine characteristics and recorded NFL performance by position group, using recorded opportunity as a denominator where available.",
    "",
    "## Data and methods",
    f"- Pooled player records: {len(players)}",
    f"- Position groups: {', '.join(sorted(players.position_group.dropna().unique()))}",
    "- Player-level pooling combines available seasons for each player.",
    "- Outcomes are expressed per 100 recorded player-play records.",
    "- Exploratory OLS models use HC3 heteroskedasticity-robust standard errors.",
    "- Combine predictors and body-size controls are standardized within each model.",
    "- Benjamini-Hochberg false-discovery-rate correction is applied across fitted models.",
    "",
    "## Strongest adjusted model associations",
]
if len(models):
    top = models.sort_values("p_value_fdr_bh").head(20)
    lines += [
        "| Position | Outcome | Predictor | N | Standardized beta | FDR p-value | R² |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for _, r in top.iterrows():
        lines.append(
            f"| {r.position_group} | {r.outcome} | {r.predictor} | {int(r.n)} | "
            f"{r.beta_standardized:.3f} | {r.p_value_fdr_bh:.4g} | {r.r_squared:.3f} |"
        )
else:
    lines.append("No models met the minimum sample and variability requirements.")

lines += [
    "",
    "## Limitations",
    "- These are observational associations, not causal effects or proof of player potential.",
    "- Player-play records are a proxy denominator, not verified snap counts.",
    "- Recorded outcome definitions and field-population rules constrain interpretation.",
    "- Position groups contain heterogeneous roles; position controls do not capture every tactical assignment.",
    "- Combine measurements may be missing non-randomly.",
    "- Small samples and multiple comparisons limit precision; FDR correction does not replace external validation.",
    "",
    "## Conclusion",
    "Pre-draft combine measurements may contain position-specific signals associated with later recorded NFL performance. The strongest relationships should be treated as hypotheses for further validation, not as a standalone talent score or definitive player-success prediction system.",
    "",
    "## Reproducibility",
    "See `final_adjusted_models.csv` and `pooled_player_analysis_dataset.csv` for model-level evidence and the analysis dataset.",
]
(OUT / "final_research_report.md").write_text("\n".join(lines), encoding="utf-8")

if len(models):
    plot = models.sort_values("p_value_fdr_bh").head(20).copy()
    plot["label"] = plot.position_group + " | " + plot.outcome + " | " + plot.predictor.str.replace("combine_", "", regex=False)
    plot = plot.sort_values("beta_standardized")
    fig, ax = plt.subplots(figsize=(12, max(6, len(plot) * .38)))
    ax.barh(plot.label, plot.beta_standardized)
    ax.axvline(0, linewidth=.8)
    ax.set_xlabel("Standardized predictor coefficient")
    ax.set_title("Top exploratory position-specific model associations")
    fig.tight_layout()
    fig.savefig(OUT / "top_model_coefficients.png", dpi=180)
    plt.close(fig)
    models.groupby("position_group").agg(
        models_fitted=("predictor", "size"),
        fdr_significant=("significant_after_fdr_0_05", "sum"),
        median_n=("n", "median")
    ).reset_index().to_csv(OUT / "model_coverage_summary.csv", index=False)

print("FINAL REPORT GENERATED")
print(f"Report: {OUT / 'final_research_report.md'}")
print(f"Outputs: {OUT.resolve()}")
