"""NFL Performance Intelligence Platform.

Run from the project root:
    streamlit run app.py

The app uses the existing src.data_loader module and processed CSV outputs.
It does not modify source datasets or statistical model results.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_loader import load_project_data, discover_data_root
from src.analytics import (
    metric_columns,
    performance_metric_columns,
    combine_metric_columns,
    metric_label,
    summarize_metric,
    player_metric_summary,
    correlation_summary,
)


# ---------------------------------------------------------------------
# Page setup and styling
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="NFL Performance Intelligence",
    page_icon="🏈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.2rem;
            max-width: 1550px;
        }
        [data-testid="stMetric"] {
            background: #151d2b;
            border: 1px solid #263448;
            padding: 14px;
            border-radius: 11px;
        }
        section[data-testid="stSidebar"] {
            background: #101722;
        }
        h1, h2, h3 { letter-spacing: -0.35px; }
        div[data-testid="stCaptionContainer"] { color: #9caec4; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------

def apply_filters(df, positions=None, seasons=None):
    """Apply optional position and season filters without mutating input."""
    result = df.copy()

    if positions is not None and "position_group" in result.columns:
        result = result[result["position_group"].isin(positions)]

    if seasons is not None and "season" in result.columns:
        result = result[result["season"].astype(str).isin([str(x) for x in seasons])]

    return result


def safe_unique_count(df, column):
    if df is None or column not in df.columns:
        return 0
    return int(df[column].nunique(dropna=True))


def numeric_values(series):
    values = pd.to_numeric(series, errors="coerce")
    return values.replace([np.inf, -np.inf], np.nan)


def show_empty(message):
    st.info(message)


def show_data_quality(data):
    st.markdown("### Loaded data sources")
    rows = []

    for name, path in (data.get("files") or {}).items():
        try:
            filename = Path(path).name
        except TypeError:
            filename = str(path)
        rows.append({
            "Dataset": str(name).replace("_", " ").title(),
            "File": filename,
            "Status": "Loaded",
        })

    for name in (data.get("missing") or []):
        rows.append({
            "Dataset": str(name).replace("_", " ").title(),
            "File": str(name),
            "Status": "Not found",
        })

    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    else:
        st.caption("The loader did not provide a source-file inventory.")


def safe_plotly_chart(fig, key):
    st.plotly_chart(fig, use_container_width=True, key=key)


def get_first_existing_column(df, candidates):
    return next((column for column in candidates if column in df.columns), None)


def render_summary(df, metric, key):
    summary = summarize_metric(df, metric)
    st.dataframe(summary, hide_index=True, use_container_width=True, key=key)


def format_statistical_table(df):
    """Format p-values in scientific notation without rounding tiny values to zero."""
    styled = df.copy()
    formatters = {}

    for column in styled.columns:
        lower = column.lower()
        if "p_value" in lower or lower in {"pvalue", "q_value", "fdr_p"}:
            styled[column] = pd.to_numeric(styled[column], errors="coerce")
            formatters[column] = lambda value: f"{value:.3e}" if pd.notna(value) else "—"
        elif lower in {"beta", "beta_standardized", "robust_se", "std_error", "standard_error"}:
            styled[column] = pd.to_numeric(styled[column], errors="coerce")
            formatters[column] = lambda value: f"{value:.4f}" if pd.notna(value) else "—"

    return styled.style.format(formatters)


# ---------------------------------------------------------------------
# Sidebar and data loading
# ---------------------------------------------------------------------

default_root = discover_data_root()

with st.sidebar:
    st.title("🏈 NFL Intelligence")
    st.caption("Performance analytics platform")
    st.divider()

    data_root = st.text_input(
        "Project data folder",
        value=str(default_root) if default_root else "",
        help=(
            "Choose the project root containing integrated_player_performance, "
            "final_statistical_analysis and final_combine_movement."
        ),
    )

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Player Explorer",
            "Performance Analysis",
            "Combine Analytics",
            "Player Comparison",
            "Research Results",
        ],
    )

    st.divider()
    st.caption(
        "Research period: 2023–2025\n\n"
        "Observational analysis. Not a validated prediction model."
    )

if not data_root:
    st.warning("Select your processed NFL project folder in the sidebar.")
    st.code(
        r"C:\Users\Lenovo\Desktop\Manas\nfl-big-data-bowl-2027\nfl-big-data-bowl-2027"
    )
    st.stop()

try:
    data = load_project_data(data_root)
except Exception as exc:
    st.error("The project data could not be loaded.")
    st.exception(exc)
    st.stop()

players = data.get("players", pd.DataFrame())
combine = data.get("combine", pd.DataFrame())
models = data.get("models", pd.DataFrame())

if players is None or players.empty:
    st.error("No integrated player-season records were loaded.")
    st.stop()

if combine is None:
    combine = pd.DataFrame()
if models is None:
    models = pd.DataFrame()

positions = (
    sorted(players["position_group"].dropna().unique().tolist())
    if "position_group" in players.columns else []
)
seasons = (
    sorted(players["season"].dropna().astype(str).unique().tolist())
    if "season" in players.columns else []
)

with st.sidebar:
    st.subheader("Global filters")
    selected_positions = st.multiselect(
        "Position groups",
        positions,
        default=positions,
        key="global_positions",
    )
    selected_seasons = st.multiselect(
        "Seasons",
        seasons,
        default=seasons,
        key="global_seasons",
    )

filtered = apply_filters(players, selected_positions, selected_seasons)

st.title("NFL Performance Intelligence")
st.caption(
    "A position-aware platform exploring pre-draft profiles, "
    "Combine movement characteristics and recorded NFL performance."
)
st.divider()


# =====================================================================
# 1. OVERVIEW
# =====================================================================

if page == "Overview":
    st.subheader("League-wide snapshot")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Player-season records", f"{len(filtered):,}")
    c2.metric("Unique players", f"{safe_unique_count(filtered, 'nfl_id'):,}")
    c3.metric("Position groups", safe_unique_count(filtered, "position_group"))
    c4.metric("Seasons", safe_unique_count(filtered, "season"))

    left, right = st.columns(2)

    with left:
        st.markdown("### Records by position")
        if "position_group" in filtered.columns and not filtered.empty:
            position_data = (
                filtered.groupby("position_group")
                .size()
                .reset_index(name="Player-season records")
            )
            fig = px.bar(
                position_data,
                x="position_group",
                y="Player-season records",
                text_auto=True,
                title="Player-season records by position",
            )
            fig.update_layout(xaxis_title="Position group", yaxis_title="Records")
            safe_plotly_chart(fig, "overview_position_chart")
        else:
            show_empty("Position-group data is unavailable.")

    with right:
        st.markdown("### Records by season")
        if "season" in filtered.columns and not filtered.empty:
            season_data = (
                filtered.groupby("season")
                .size()
                .reset_index(name="Player-season records")
            )
            season_data["season"] = season_data["season"].astype(str)
            fig = px.bar(
                season_data,
                x="season",
                y="Player-season records",
                text_auto=True,
                title="Player-season records by season",
            )
            safe_plotly_chart(fig, "overview_season_chart")
        else:
            show_empty("Season data is unavailable.")

    st.divider()
    st.markdown("### Position group coverage")

    if "position_group" in filtered.columns and "nfl_id" in filtered.columns:
        coverage = (
            filtered.groupby("position_group")
            .agg(
                Player_Season_Records=("nfl_id", "size"),
                Unique_Players=("nfl_id", "nunique"),
            )
            .reset_index()
        )
        st.dataframe(coverage, hide_index=True, use_container_width=True)

    st.divider()
    st.markdown("### Research scope")

    a, b, c = st.columns(3)
    a.info("**Pre-draft profile**\n\nPhysical measurements, athletic tests and available NGS scores.")
    b.info("**NFL performance**\n\nPosition-specific production, efficiency and opportunity measures.")
    c.info("**Movement analytics**\n\nDescriptive analysis of detailed Combine drill tracking features.")

    st.warning(
        "Combine drill movement features are explored separately. "
        "They were not included in the 140 final regression models."
    )
    show_data_quality(data)


# =====================================================================
# 2. PLAYER EXPLORER
# =====================================================================

elif page == "Player Explorer":
    st.subheader("Player Explorer")
    st.caption(
        "Search using an NFL player ID. The integrated player-season "
        "files use IDs as the stable player identifier."
    )

    if "nfl_id" not in filtered.columns:
        show_empty("NFL ID is not available in the selected dataset.")
    else:
        query = st.text_input(
            "Enter NFL player ID",
            placeholder="Example: 56040",
            key="player_search_id",
        ).strip()

        if not query:
            st.info("Enter an NFL ID to view that player's season-level information.")
        else:
            view = filtered.copy()
            view["_player_id_text"] = view["nfl_id"].astype(str)
            view = view[
                view["_player_id_text"].str.contains(
                    query, case=False, na=False, regex=False
                )
            ].drop(columns=["_player_id_text"])

            st.metric("Matching player-season records", f"{len(view):,}")

            if view.empty:
                st.warning("No matching player was found.")
            else:
                preferred = [
                    "nfl_id", "position_group", "nfl_position",
                    "season", "draft_year", "player_play_records",
                ]
                display_columns = [c for c in preferred if c in view.columns]
                metrics = performance_metric_columns(view)
                display_columns += [c for c in metrics if c not in display_columns]

                if display_columns:
                    st.dataframe(
                        view[display_columns],
                        hide_index=True,
                        use_container_width=True,
                        height=min(600, max(120, 38 * (len(view) + 1))),
                    )

                st.divider()
                st.markdown("### Player metric profile")

                available = [c for c in metrics if numeric_values(view[c]).notna().any()]
                if available:
                    selected_metric = st.selectbox(
                        "Select a metric",
                        available,
                        format_func=metric_label,
                        key="player_profile_metric",
                    )
                    render_summary(view, selected_metric, "player_profile_summary")
                else:
                    show_empty("No numeric performance metrics are available for this player.")


# =====================================================================
# 3. PERFORMANCE ANALYSIS
# =====================================================================

elif page == "Performance Analysis":
    st.subheader("Performance Analysis")

    metrics = performance_metric_columns(filtered)
    keywords = [
        "rate", "count", "yards", "pressure", "sack", "tackle",
        "target", "reception", "touchdown", "completion",
        "pass_", "rush_", "interception", "forced_fumble",
    ]
    preferred_metrics = [
        c for c in metrics
        if any(word in c.lower() for word in keywords)
    ]
    if not preferred_metrics:
        preferred_metrics = metrics

    if preferred_metrics:
        selected_metric = st.selectbox(
            "Select performance metric",
            preferred_metrics,
            format_func=metric_label,
            key="performance_metric",
        )

        # Position filter is independent from the global filter.
        performance_positions = (
            sorted(players["position_group"].dropna().unique().tolist())
            if "position_group" in players.columns else []
        )
        performance_seasons = (
            selected_seasons if selected_seasons else seasons
        )

        selected_performance_positions = st.multiselect(
            "Compare position groups",
            performance_positions,
            default=performance_positions,
            key="performance_position_filter",
        )

        performance_data = apply_filters(
            players,
            selected_performance_positions,
            performance_seasons,
        )

        chart_data = performance_data.copy()
        chart_data[selected_metric] = numeric_values(chart_data[selected_metric])
        chart_data = chart_data.dropna(subset=[selected_metric])

        if chart_data.empty:
            show_empty("No valid observations for this metric.")
        elif "position_group" in chart_data.columns:
            fig = px.box(
                chart_data,
                x="position_group",
                y=selected_metric,
                color="position_group",
                points="outliers",
                title=f"{metric_label(selected_metric)} by position",
            )
            fig.update_layout(
                showlegend=False,
                xaxis_title="Position group",
                yaxis_title=metric_label(selected_metric),
            )
            safe_plotly_chart(fig, "performance_boxplot")
        else:
            fig = px.histogram(
                chart_data,
                x=selected_metric,
                title=metric_label(selected_metric),
            )
            safe_plotly_chart(fig, "performance_histogram")

        st.markdown("### Descriptive statistics")

        if "position_group" in chart_data.columns:
            rows = []
            for position in selected_performance_positions:
                subset = chart_data[chart_data["position_group"] == position]
                if subset.empty:
                    continue
                values = numeric_values(subset[selected_metric]).dropna()
                rows.append({
                    "Position group": position,
                    "Observations": int(values.count()),
                    "Mean": values.mean(),
                    "Median": values.median(),
                    "Standard deviation": values.std(),
                    "Minimum": values.min(),
                    "Maximum": values.max(),
                })
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        else:
            render_summary(chart_data, selected_metric, "performance_summary")
    else:
        show_empty("No suitable performance metrics were detected for the current filters.")

    st.divider()
    st.markdown("### Combine and performance relationship explorer")

    predictors = [
        c for c in metric_columns(filtered, include_combine=True)
        if c.startswith("combine_")
    ]
    outcomes = performance_metric_columns(filtered)

    if predictors and outcomes:
        left, right = st.columns(2)
        with left:
            xcol = st.selectbox(
                "Combine predictor",
                predictors,
                format_func=metric_label,
                key="relationship_predictor",
            )
        with right:
            ycol = st.selectbox(
                "Performance outcome",
                outcomes,
                format_func=metric_label,
                key="relationship_outcome",
            )

        plot_columns = [xcol, ycol]
        if "position_group" in filtered.columns:
            plot_columns.append("position_group")

        plot = filtered[plot_columns].copy()
        plot[xcol] = numeric_values(plot[xcol])
        plot[ycol] = numeric_values(plot[ycol])
        plot = plot.dropna(subset=[xcol, ycol])

        if len(plot) >= 3 and plot[xcol].nunique() > 1 and plot[ycol].nunique() > 1:
            fig = px.scatter(
                plot,
                x=xcol,
                y=ycol,
                color="position_group" if "position_group" in plot.columns else None,
                title=f"{metric_label(ycol)} vs {metric_label(xcol)}",
                trendline="ols",
                hover_data=["position_group"] if "position_group" in plot.columns else None,
            )
            safe_plotly_chart(fig, "combine_performance_scatter")

            stats = correlation_summary(plot, xcol, ycol)
            if stats:
                a, b, c = st.columns(3)
                a.metric("Complete observations", stats["observations"])
                b.metric("Pearson correlation", f'{stats["pearson_r"]:.3f}')
                c.metric("Spearman correlation", f'{stats["spearman_rho"]:.3f}')
                st.caption(
                    "These are descriptive correlations, not causal effects "
                    "or validated predictions."
                )
        else:
            show_empty("At least three complete, non-constant observations are needed.")
    else:
        show_empty("Suitable Combine predictors and performance outcomes are not both available.")


# =====================================================================
# 4. COMBINE ANALYTICS
# =====================================================================

elif page == "Combine Analytics":
    st.subheader("Combine and Movement Analytics")

    if combine.empty:
        st.warning(
            "Combine movement data was not found. Expected file: "
            "final_combine_movement/combine_player_drill_features.csv"
        )
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Player-drill records", f"{len(combine):,}")
        c2.metric("Unique players", f"{safe_unique_count(combine, 'nfl_id'):,}")
        c3.metric("Drill types", f"{safe_unique_count(combine, 'drill_type'):,}")

        st.divider()
        movement_features = combine_metric_columns(combine)

        if movement_features:
            st.markdown("### Movement feature distribution")
            selected_feature = st.selectbox(
                "Select movement feature",
                movement_features,
                format_func=metric_label,
                key="combine_feature",
            )

            distribution = numeric_values(combine[selected_feature]).dropna()
            if not distribution.empty:
                distribution_frame = pd.DataFrame({selected_feature: distribution})
                fig = px.histogram(
                    distribution_frame,
                    x=selected_feature,
                    nbins=35,
                    title=f"Distribution of {metric_label(selected_feature)}",
                )
                safe_plotly_chart(fig, "combine_feature_distribution")
                render_summary(combine, selected_feature, "combine_feature_summary")
        else:
            show_empty("No numeric movement features were found.")

        st.divider()
        st.markdown("### Drill-level filters")
        drill_data = combine.copy()

        if "drill_type" in drill_data.columns:
            drill_types = sorted(drill_data["drill_type"].dropna().astype(str).unique())
            selected_drills = st.multiselect(
                "Drill type",
                drill_types,
                default=drill_types,
                key="combine_drill_filter",
            )
            drill_data = drill_data[drill_data["drill_type"].astype(str).isin(selected_drills)]

        if "combine_position" in drill_data.columns:
            combine_positions = sorted(
                drill_data["combine_position"].dropna().astype(str).unique()
            )
            selected_combine_positions = st.multiselect(
                "Combine position",
                combine_positions,
                default=combine_positions,
                key="combine_position_filter",
            )
            drill_data = drill_data[
                drill_data["combine_position"].astype(str).isin(selected_combine_positions)
            ]

        display_columns = [
            c for c in [
                "nfl_id", "draft_year", "combine_position",
                "nfl_position", "drill_type", "drill_name",
            ]
            if c in drill_data.columns
        ]
        display_columns += [
            c for c in movement_features if c not in display_columns
        ][:12]

        st.metric("Filtered drill records", f"{len(drill_data):,}")
        if display_columns:
            st.dataframe(
                drill_data[display_columns].head(500),
                hide_index=True,
                use_container_width=True,
                height=450,
            )

        st.caption(
            "The movement dataset contains player-drill-level features. "
            "Multiple drill records may belong to the same player. These "
            "descriptive features were not included in the final 140 regression models."
        )


# =====================================================================
# 5. PLAYER COMPARISON
# =====================================================================

elif page == "Player Comparison":
    st.subheader("Player Comparison")

    if "nfl_id" not in filtered.columns:
        show_empty("NFL ID is not available.")
    else:
        position_options = (
            sorted(filtered["position_group"].dropna().unique().tolist())
            if "position_group" in filtered.columns else []
        )

        if position_options:
            chosen_position = st.selectbox(
                "Compare within position group",
                position_options,
                key="comparison_position",
            )
            pool = filtered[filtered["position_group"] == chosen_position].copy()
        else:
            pool = filtered.copy()

        pool["_id_text"] = pool["nfl_id"].astype(str)
        available_ids = sorted(pool["_id_text"].dropna().unique().tolist())

        selected_ids = st.multiselect(
            "Select 2–6 players by NFL ID",
            available_ids,
            default=available_ids[:2],
            max_selections=6,
            key="comparison_player_ids",
        )

        if len(selected_ids) < 2:
            st.info("Select at least two players to compare.")
        else:
            comparison = pool[pool["_id_text"].isin(selected_ids)].copy()

            if "season" in comparison.columns:
                season_options = sorted(
                    comparison["season"].dropna().astype(str).unique().tolist()
                )
                chosen_season = st.selectbox(
                    "Select season",
                    ["All seasons"] + season_options,
                    key="comparison_season",
                )
                if chosen_season != "All seasons":
                    comparison = comparison[
                        comparison["season"].astype(str) == chosen_season
                    ]

            display_cols = [
                c for c in [
                    "nfl_id", "position_group", "nfl_position",
                    "season", "player_play_records",
                ]
                if c in comparison.columns
            ]
            st.markdown("### Selected players")
            st.dataframe(
                comparison[display_cols].drop_duplicates(),
                hide_index=True,
                use_container_width=True,
            )

            comparison_metrics = performance_metric_columns(comparison)
            if not comparison_metrics:
                show_empty("No suitable performance metrics are available.")
            else:
                selected_metric = st.selectbox(
                    "Metric to compare",
                    comparison_metrics,
                    format_func=metric_label,
                    key="comparison_metric",
                )
                summary = player_metric_summary(comparison, selected_metric)

                if summary.empty:
                    st.warning("No valid observations for this comparison.")
                else:
                    summary["nfl_id"] = summary["nfl_id"].astype(str)
                    fig = px.bar(
                        summary,
                        x="nfl_id",
                        y=selected_metric,
                        text_auto=".3f",
                        title=f"Player comparison: {metric_label(selected_metric)}",
                        labels={
                            "nfl_id": "NFL player ID",
                            selected_metric: metric_label(selected_metric),
                        },
                    )
                    fig.update_xaxes(
                        type="category",
                        categoryorder="array",
                        categoryarray=selected_ids,
                    )
                    safe_plotly_chart(fig, "player_comparison_chart")
                    st.dataframe(summary, hide_index=True, use_container_width=True)
                    st.caption(
                        "When All seasons is selected, the chart shows the mean "
                        "of available player-season values. It is not a career total."
                    )


# =====================================================================
# 6. RESEARCH RESULTS
# =====================================================================

elif page == "Research Results":
    st.subheader("Final Statistical Analysis")

    if models.empty:
        st.warning("Final adjusted model results were not found.")
    else:
        st.metric("Models fitted", f"{len(models):,}")
        st.markdown("### Explore model results")

        fdr_candidates = [
            "fdr_p_value", "fdr_adjusted_p", "q_value",
            "fdr_p", "p_adj", "p_value_fdr",
        ]
        raw_p_candidates = ["p_value", "pvalue", "p_val", "p"]

        fdr_col = get_first_existing_column(models, fdr_candidates)
        raw_p_col = get_first_existing_column(models, raw_p_candidates)

        result_table = models.copy()

        filter_specs = [
            ("position_group", "Position group", "model_position_filter"),
            ("outcome", "Outcome", "model_outcome_filter"),
            ("predictor", "Predictor", "model_predictor_filter"),
        ]

        filter_columns = st.columns(3)
        for index, (column, label, key) in enumerate(filter_specs):
            if column in result_table.columns:
                options = sorted(result_table[column].dropna().astype(str).unique().tolist())
                with filter_columns[index]:
                    selected = st.multiselect(
                        label,
                        options,
                        default=options,
                        key=key,
                    )
                result_table = result_table[
                    result_table[column].astype(str).isin(selected)
                ]

        sort_col = fdr_col or raw_p_col
        if sort_col:
            result_table[sort_col] = pd.to_numeric(
                result_table[sort_col], errors="coerce"
            )
            result_table = result_table.sort_values(
                sort_col, ascending=True, na_position="last"
            )

        st.markdown("### Filtered model summary")
        st.caption(f"Showing {len(result_table):,} of {len(models):,} models.")

        preferred_columns = [
            "position_group", "outcome", "predictor", "n",
            "beta_standardized", "beta", "robust_se",
            "std_error", "p_value", fdr_col,
        ]
        display_columns = []
        for column in preferred_columns:
            if column and column in result_table.columns and column not in display_columns:
                display_columns.append(column)

        if not display_columns:
            display_columns = result_table.columns.tolist()

        display_table = result_table[display_columns].copy()
        st.dataframe(
            format_statistical_table(display_table),
            hide_index=True,
            use_container_width=True,
            height=480,
        )

        st.download_button(
            "Download filtered model results (CSV)",
            data=result_table.to_csv(index=False).encode("utf-8"),
            file_name="filtered_model_results.csv",
            mime="text/csv",
            key="download_model_results",
        )

        st.divider()
        st.markdown("### FDR-adjusted significance overview")

        if fdr_col:
            valid_fdr = pd.to_numeric(models[fdr_col], errors="coerce").dropna()
            significant = int((valid_fdr < 0.05).sum())
            not_significant = int((valid_fdr >= 0.05).sum())

            a, b, c = st.columns(3)
            a.metric("Models below FDR 0.05", significant)
            b.metric("Models at or above FDR 0.05", not_significant)
            c.metric("Models with valid FDR values", len(valid_fdr))

            st.warning(
                "None of the 140 models passed the 0.05 FDR-adjusted "
                "significance threshold. The reported associations are "
                "exploratory and should not be interpreted as causal "
                "relationships or validated player-success predictions."
            )
        else:
            st.warning(
                "An FDR-adjusted p-value column was not detected. "
                "Check the model CSV column names before interpreting significance."
            )

    st.divider()
    st.markdown("### Final research report")

    report_text = data.get("report")
    if report_text:
        with st.expander("Open complete research report", expanded=False):
            st.markdown(report_text)
    else:
        st.info(
            "The loader did not return report text. The report may still exist "
            "in final_project_results/final_research_report.md."
        )
        report_path = Path(data_root) / "final_project_results" / "final_research_report.md"
        if report_path.exists():
            with st.expander("Open final_research_report.md", expanded=False):
                st.markdown(report_path.read_text(encoding="utf-8"))

    report_image = (
        Path(data_root) / "final_project_results" / "top_model_coefficients.png"
    )
    if report_image.exists():
        st.markdown("### Top model coefficients")
        st.image(str(report_image), use_container_width=True)

    st.divider()
    st.caption(
        "NFL Performance Intelligence | 2023–2025 cohorts | "
        "Exploratory observational research"
    )
