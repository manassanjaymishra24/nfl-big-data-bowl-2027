# NFL Big Data Bowl 2027 — NFL Performance Intelligence

A position-aware NFL analytics and research project examining how pre-draft profiles, physical and athletic measurements, Combine-drill movement characteristics, opportunity, and recorded NFL performance relate across the 2023–2025 cohorts.

The project combines a Python research workflow with an interactive Streamlit dashboard for exploring player-season data, position-specific performance measures, Combine movement features, and statistical model results.

> **Research note:** This is observational and exploratory research. Associations are not evidence of causation, and the fitted models are not validated player-success prediction models.

## Project at a glance

- **Study period:** 2023–2025
- **Position groups:** WR/TE, DB, DL, and OL
- **Integrated analysis dataset:** 497 unique players and 922 player-season records
- **Final statistical analysis:** 140 OLS models using HC3 robust standard errors
- **Multiple-testing result:** No model passed the 0.05 false-discovery-rate (FDR) adjusted significance threshold
- **Dashboard:** Six interactive Streamlit pages

Counts refer to the final integrated project outputs and may differ from raw source-file counts because the analysis uses audited joins, defined cohorts, and analysis-specific inclusion rules.

## Research questions

1. How do measurable pre-draft traits relate to position-specific NFL performance?
2. How do production and efficiency measures compare across position groups and seasons?
3. What can detailed Combine-drill tracking reveal about movement characteristics?
4. How should performance be interpreted alongside player opportunity and exposure?
5. How consistent are exploratory associations across position groups and outcomes?

## Dashboard

| Page | Purpose |
|---|---|
| **Overview** | Cohort snapshot, position/season coverage, and loaded data sources |
| **Player Explorer** | Search player-season records by NFL player ID and inspect available metrics |
| **Performance Analysis** | Explore position-aware performance measures and descriptive relationships |
| **Combine Analytics** | Inspect Combine-drill movement features |
| **Player Comparison** | Compare selected players on available metrics |
| **Research Results** | Review model estimates, FDR-adjusted results, and the final research report |

The dashboard applies position and season filters and uses processed project outputs. It does not need the full raw tracking files to launch.

## Data and analytical workflow

1. **Data auditing and validation** — inspect schemas, identifiers, missingness, duplicates, measurement coverage, and join integrity.
2. **Player-season integration** — build position-group-specific player-season datasets.
3. **Opportunity-aware measures** — interpret performance alongside `player_play_records`, used as an exposure proxy.
4. **Combine movement feature engineering** — derive descriptive features from validated Combine-drill tracking sequences.
5. **Statistical modelling** — fit position-/outcome-specific OLS models with HC3 robust standard errors and adjust for multiple testing using FDR.
6. **Reporting and exploration** — publish processed outputs and expose selected results through the Streamlit dashboard.

### Important analytical distinctions

- `player_play_records` is an **exposure proxy**, not a verified snap count.
- Combine-drill movement features are analyzed separately and were **not included** in the 140 final regression models.
- The models are associational. They do not establish causality or demonstrate out-of-sample predictive performance.
- Raw p-values should be treated as exploratory; none of the 140 models passed the 0.05 FDR-adjusted threshold.
- The study covers the players and cohorts represented in the supplied data. Findings should not be generalized to all eligible NFL athletes.

## Repository structure

```text
nfl-big-data-bowl-2027/
├── dashboard/
│   ├── app.py
│   ├── requirements.txt
│   ├── README.md
│   └── src/
│       ├── __init__.py
│       ├── analytics.py
│       └── data_loader.py
├── research/
│   ├── 01_final_validation.py
│   ├── 02_final_statistical_analysis.py
│   ├── 03_generate_final_report.py
│   ├── integrated_player_performance/
│   ├── final_combine_movement/
│   ├── final_statistical_analysis/
│   └── final_project_results/
├── NFL_Player_Success_Methodology_v1.docx
├── .gitignore
└── README.md
```

The `research/` directory contains analysis scripts, audit outputs, processed datasets, and final results included in the published project. Intermediate files may evolve as the research is refined.

## Run the dashboard locally

### 1. Clone the repository

```bash
git clone https://github.com/manassanjaymishra24/nfl-big-data-bowl-2027.git
cd nfl-big-data-bowl-2027
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
cd dashboard
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
cd dashboard
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Start Streamlit

```bash
python -m streamlit run app.py
```

The dashboard should open at `http://localhost:8501`.

### 5. Select the processed research-data folder

The dashboard needs the processed `research/` outputs. In the sidebar, set **Project data folder** to the repository's `research` directory if it is not discovered automatically.

The required processed outputs include:

- `integrated_player_performance/`
- `final_statistical_analysis/`

Combine Analytics and Research Results also use their corresponding processed output folders when available.

## Reproducing the research

The principal final-stage scripts are:

```text
research/01_final_validation.py
research/02_final_statistical_analysis.py
research/03_generate_final_report.py
```

Run them in an environment with the required Python dependencies and original source datasets available in the expected locations. Review each script's input/output paths before execution. Raw NFL source datasets are not included in this repository.

The published processed outputs allow dashboard exploration without downloading or processing the full raw tracking data.

## Results and interpretation

The final analysis contains 140 OLS models with HC3 robust standard errors. None passed the 0.05 FDR-adjusted significance threshold. Unadjusted associations should therefore be treated as hypothesis-generating rather than confirmatory evidence.

The Combine movement analysis provides a separate descriptive feature set. It should not be represented as an input to, or a demonstrated predictor in, the final regression analysis.

See:

- `research/final_project_results/final_research_report.md`
- `research/final_statistical_analysis/`
- `research/final_combine_movement/`

## Limitations

- The analysis is observational and cannot establish causal effects.
- `player_play_records` is an exposure proxy and should not be described as verified snaps.
- Cohort and source-data coverage constrain generalizability.
- Coaching, scheme, teammate quality, role, and other contextual factors may be incompletely measured.
- The final regression results do not establish a validated prediction system.
- Combine movement features are descriptive and were analyzed separately from the final regression models.

## Data availability and usage

Raw NFL tracking and player-play source files are not included in this repository. The repository contains selected code, documentation, and processed research outputs. Users must obtain the original data from its authorized source and comply with its terms of use before attempting full reproduction.

Check the source dataset's license and competition rules before redistributing data or derived files elsewhere.

## Technologies

- Python
- Pandas and NumPy
- Statsmodels / statistical modelling
- Streamlit
- Plotly
- Git and GitHub

See `dashboard/requirements.txt` for the dashboard's declared dependencies.

## Author

**NFL Big Data Bowl 2027 — NFL Performance Intelligence**

GitHub: [manassanjaymishra24](https://github.com/manassanjaymishra24)

---

*This repository documents an evolving research project. Interpret results in the context of the stated cohort, exposure definitions, model specification, and limitations.*
