# NFL Player Performance and Development: Final Research Results

## Research objective
Examine descriptive relationships between pre-draft combine characteristics and recorded NFL performance by position group, using recorded opportunity as a denominator where available.

## Data and methods
- Pooled player records: 497
- Position groups: DB, DL, OL, WR_TE
- Player-level pooling combines available seasons for each player.
- Outcomes are expressed per 100 recorded player-play records.
- Exploratory OLS models use HC3 heteroskedasticity-robust standard errors.
- Combine predictors and body-size controls are standardized within each model.
- Benjamini-Hochberg false-discovery-rate correction is applied across fitted models.

## Strongest adjusted model associations
| Position | Outcome | Predictor | N | Standardized beta | FDR p-value | R² |
|---|---|---|---:|---:|---:|---:|
| WR_TE | yac_rate | combine_combine_height | 140 | -11.599 | 0.11 | 0.039 |
| OL | pressure_allowed_rate | combine_arm_length | 120 | 0.666 | 0.11 | 0.104 |
| DL | quick_pressure_rate | combine_ngs_final_score | 114 | 0.294 | 0.11 | 0.354 |
| DL | quick_pressure_rate | combine_ten_yd_split | 91 | -0.517 | 0.11 | 0.348 |
| OL | pressure_allowed_rate | combine_wing_span | 120 | 0.673 | 0.1255 | 0.100 |
| WR_TE | yac_rate | combine_combine_weight | 140 | 10.648 | 0.1255 | 0.039 |
| DL | quick_pressure_rate | combine_ngs_college_production_score | 114 | 0.303 | 0.1255 | 0.355 |
| OL | sack_allowed_rate | combine_arm_length | 120 | 0.104 | 0.1856 | 0.061 |
| DB | sack_rate | combine_ngs_college_production_score | 117 | 0.019 | 0.2187 | 0.070 |
| DB | quick_pressure_rate | combine_ngs_final_score | 59 | -0.130 | 0.2187 | 0.113 |
| DL | quick_pressure_rate | combine_broad_jump | 94 | 0.349 | 0.2214 | 0.350 |
| WR_TE | receiving_yards_rate | combine_ngs_college_production_score | 139 | 10.842 | 0.2214 | 0.085 |
| WR_TE | yac_rate | combine_ngs_college_production_score | 139 | 5.987 | 0.2214 | 0.076 |
| DB | tackle_rate | combine_ngs_athleticism_score | 115 | -0.372 | 0.2214 | 0.104 |
| OL | sack_allowed_rate | combine_forty | 94 | -0.095 | 0.2214 | 0.107 |
| DL | quick_pressure_rate | combine_forty | 91 | -0.359 | 0.2621 | 0.317 |
| WR_TE | yac_rate | combine_wing_span | 140 | -8.698 | 0.3193 | 0.066 |
| OL | sack_allowed_rate | combine_ngs_athleticism_score | 120 | 0.083 | 0.3193 | 0.060 |
| OL | sack_allowed_rate | combine_vertical | 100 | 0.105 | 0.3235 | 0.089 |
| DL | quick_pressure_rate | combine_combine_weight | 114 | -0.297 | 0.3235 | 0.275 |

## Limitations
- These are observational associations, not causal effects or proof of player potential.
- Player-play records are a proxy denominator, not verified snap counts.
- Recorded outcome definitions and field-population rules constrain interpretation.
- Position groups contain heterogeneous roles; position controls do not capture every tactical assignment.
- Combine measurements may be missing non-randomly.
- Small samples and multiple comparisons limit precision; FDR correction does not replace external validation.

## Conclusion
Pre-draft combine measurements may contain position-specific signals associated with later recorded NFL performance. The strongest relationships should be treated as hypotheses for further validation, not as a standalone talent score or definitive player-success prediction system.

## Reproducibility
See `final_adjusted_models.csv` and `pooled_player_analysis_dataset.csv` for model-level evidence and the analysis dataset.