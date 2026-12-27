"""Interactive NASDAQ-Listed Securities EDA Dashboard (Streamlit)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from charts import (
    plot_area_chart,
    plot_bar_chart,
    plot_box_plot,
    plot_count_plot,
    plot_heatmap,
    plot_histogram,
    plot_line_chart,
    plot_pie_chart,
    plot_scatter_chart,
    plot_violin_plot,
)
from filters import (
    DEFAULT_DATA_PATH,
    apply_filters,
    compute_kpis,
    get_column_types,
    load_and_clean_data,
)

st.set_page_config(
    page_title="NASDAQ-Listed Securities | EDA Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for clean, professional KPI cards and section headers
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .kpi-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #0F766E;
        border-radius: 8px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.5rem;
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0F172A;
        margin-top: 0.15rem;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #64748B;
        margin-top: 0.1rem;
    }
    .section-header {
        font-size: 1.15rem;
        font-weight: 700;
        color: #0F172A;
        border-bottom: 2px solid #0F766E;
        padding-bottom: 0.3rem;
        margin-top: 1.2rem;
        margin-bottom: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_dataset(file_path: str) -> tuple[pd.DataFrame, dict]:
    return load_and_clean_data(file_path)


def _render_kpi_card(label: str, value: str, sub: str = "") -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_figure(fig: plt.Figure) -> None:
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def main() -> None:
    data_dir = Path(__file__).resolve().parent / "data"
    csv_files = sorted(data_dir.glob("*.csv")) if data_dir.exists() else []
    default_idx = 0
    for i, f in enumerate(csv_files):
        if f.name == DEFAULT_DATA_PATH.name:
            default_idx = i
            break

    if not csv_files:
        st.error(f"No CSV files found in `{data_dir}`. Place `nasdaq-listed (1).csv` inside `data/`.")
        return

    with st.sidebar:
        st.title("Dashboard Controls")
        selected_file = st.selectbox(
            "Dataset File",
            options=csv_files,
            index=default_idx,
            format_func=lambda p: p.name,
        )

    df, cleaning_report = get_dataset(str(selected_file))
    col_types = get_column_types(df)
    numeric_cols = col_types["numeric"]
    categorical_cols = col_types["categorical"]
    datetime_cols = col_types["datetime"]

    # Determine default filter columns
    primary_cat = "Asset_Class" if "Asset_Class" in categorical_cols else (categorical_cols[0] if categorical_cols else None)
    multi_cat = "Security_Type" if "Security_Type" in categorical_cols else (categorical_cols[1] if len(categorical_cols) > 1 else primary_cat)
    default_num = "Name_Length" if "Name_Length" in numeric_cols else (numeric_cols[0] if numeric_cols else None)
    seq_col = "Listing_Sequence" if "Listing_Sequence" in df.columns else None
    dt_col = datetime_cols[0] if datetime_cols else None

    # Initialize session_state defaults for Reset button
    def _reset_filters() -> None:
        st.session_state["filter_category"] = "All"
        if multi_cat:
            st.session_state["filter_multiselect"] = []
        if default_num:
            st.session_state["filter_num_col"] = default_num
            n_min = float(df[default_num].min())
            n_max = float(df[default_num].max())
            st.session_state["filter_num_range"] = (n_min, n_max)
        if seq_col:
            st.session_state["filter_seq_range"] = (int(df[seq_col].min()), int(df[seq_col].max()))
        if dt_col:
            st.session_state["filter_date_range"] = (df[dt_col].min().date(), df[dt_col].max().date())
        st.session_state["filter_search"] = ""

    if "filter_search" not in st.session_state:
        _reset_filters()

    with st.sidebar:
        st.markdown("---")
        st.button("Reset / Clear Filters", on_click=_reset_filters, use_container_width=True, type="primary")

        # 1. Search / Text Filter
        search_query = st.text_input(
            "Search / Keyword Filter",
            key="filter_search",
            placeholder="e.g., Apple, ETF, Acquisition, AAPL...",
        )

        # 2. Category Filter (Dropdown)
        selected_categories: list[str] | None = None
        if primary_cat:
            cat_options = ["All"] + sorted(df[primary_cat].dropna().astype(str).unique().tolist())
            chosen_cat = st.selectbox(
                f"Category Filter ({primary_cat.replace('_', ' ')})",
                options=cat_options,
                key="filter_category",
            )
            if chosen_cat != "All":
                selected_categories = [chosen_cat]

        # 3. Multi-Select Filter
        selected_multi: list[str] | None = None
        if multi_cat:
            multi_options = sorted(df[multi_cat].dropna().astype(str).unique().tolist())
            selected_multi = st.multiselect(
                f"Multi-Select ({multi_cat.replace('_', ' ')})",
                options=multi_options,
                key="filter_multiselect",
                placeholder="Select one or more...",
            )

        # 4. Numerical Range Slider
        num_col_selected = None
        num_range_selected = None
        if numeric_cols:
            num_col_selected = st.selectbox(
                "Numerical Metric",
                options=numeric_cols,
                key="filter_num_col",
                format_func=lambda c: c.replace("_", " "),
            )
            col_min = float(df[num_col_selected].min())
            col_max = float(df[num_col_selected].max())
            if col_min < col_max:
                current_range = st.session_state.get("filter_num_range", (col_min, col_max))
                clamped_low = max(col_min, min(float(current_range[0]), col_max))
                clamped_high = min(col_max, max(float(current_range[1]), clamped_low))
                num_range_selected = st.slider(
                    f"Range: {num_col_selected.replace('_', ' ')}",
                    min_value=col_min,
                    max_value=col_max,
                    value=(clamped_low, clamped_high),
                    key="filter_num_range",
                )

        # 5. Date / Time Range or Listing Sequence Range Filter
        date_range_selected = None
        seq_range_selected = None
        if dt_col:
            min_d = df[dt_col].min().date()
            max_d = df[dt_col].max().date()
            picked_dates = st.date_input(
                f"Date Range ({dt_col.replace('_', ' ')})",
                value=(min_d, max_d),
                min_value=min_d,
                max_value=max_d,
                key="filter_date_range",
            )
            if isinstance(picked_dates, tuple) and len(picked_dates) == 2:
                date_range_selected = (pd.Timestamp(picked_dates[0]), pd.Timestamp(picked_dates[1]))
        elif seq_col:
            s_min = int(df[seq_col].min())
            s_max = int(df[seq_col].max())
            seq_range_selected = st.slider(
                "Sequence Range (Alphabetical Order)",
                min_value=s_min,
                max_value=s_max,
                key="filter_seq_range",
            )

        st.markdown("---")
        st.caption(
            f"Loaded **{cleaning_report['clean_rows']:,}** clean rows "
            f"({cleaning_report['final_columns']} columns) from `{cleaning_report['file_name']}`."
        )

    # Apply all linked filters simultaneously
    filtered_df = apply_filters(
        df,
        category_col=primary_cat,
        selected_categories=selected_categories,
        multiselect_col=multi_cat,
        selected_multiselect=selected_multi,
        numeric_col=num_col_selected,
        numeric_range=num_range_selected,
        sequence_col=seq_col,
        sequence_range=seq_range_selected,
        datetime_col=dt_col,
        date_range=date_range_selected,
        search_query=search_query,
    )

    # Header
    st.title("NASDAQ-Listed Securities Explorer")
    st.markdown(
        "Interactive Exploratory Data Analysis (EDA) dashboard for NASDAQ-listed equities, ETFs, "
        "ADRs, and SPAC-related instruments. Use the sidebar filters to dynamically update all 10 charts and KPIs."
    )

    # KPI Cards Row
    kpis = compute_kpis(filtered_df, total_universe=len(df))
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        _render_kpi_card(
            "Filtered Securities",
            f"{kpis['total_records']:,}",
            f"{kpis['pct_universe']:.1f}% of {len(df):,} total",
        )
    with k2:
        _render_kpi_card(
            "Avg Name Length",
            f"{kpis['avg_name_len']:.1f} chars",
            f"Avg Ticker: {kpis['avg_ticker_len']:.2f} chars",
        )
    with k3:
        _render_kpi_card(
            "Name Length Range",
            f"{kpis['min_name_len']} – {kpis['max_name_len']}",
            "Min to Max characters",
        )
    with k4:
        _render_kpi_card(
            "ETF Count & Share",
            f"{kpis['etf_count']:,}",
            f"{kpis['etf_share']:.1f}% of selection",
        )
    with k5:
        _render_kpi_card(
            "Top Security Type",
            kpis["top_security_type"],
            "Most frequent instrument",
        )

    # Section 1: Market Composition & Category Breakdown
    st.markdown('<div class="section-header">1. Market Composition & Category Breakdown</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        _render_figure(plot_pie_chart(filtered_df, col=primary_cat or "Asset_Class"))
    with c2:
        _render_figure(plot_count_plot(filtered_df, cat_col=multi_cat or "Security_Type"))

    # Section 2: Structural & Naming Distributions
    st.markdown('<div class="section-header">2. Structural & Naming Distributions</div>', unsafe_allow_html=True)
    c3, c4 = st.columns(2)
    with c3:
        _render_figure(plot_histogram(filtered_df, col=num_col_selected or "Name_Length"))
    with c4:
        _render_figure(plot_bar_chart(filtered_df, cat_col=multi_cat or "Security_Type", val_col=num_col_selected or "Name_Length"))

    c5, c6 = st.columns(2)
    with c5:
        _render_figure(plot_box_plot(filtered_df, cat_col=multi_cat or "Security_Type", val_col=num_col_selected or "Name_Length"))
    with c6:
        _render_figure(plot_violin_plot(filtered_df, cat_col=primary_cat or "Asset_Class", val_col="Word_Count" if "Word_Count" in filtered_df.columns else (num_col_selected or "Name_Length")))

    # Section 3: Alphabetical Sequence & Cumulative Trends
    st.markdown('<div class="section-header">3. Alphabetical Sequence & Cumulative Trends</div>', unsafe_allow_html=True)
    seq_group_col = "Initial_Letter" if "Initial_Letter" in filtered_df.columns else (primary_cat or "Asset_Class")
    c7, c8 = st.columns(2)
    with c7:
        _render_figure(plot_line_chart(filtered_df, seq_col=seq_group_col, metric_col=num_col_selected or "Name_Length"))
    with c8:
        _render_figure(plot_area_chart(filtered_df, seq_col=seq_group_col))

    # Section 4: Feature Relationships & Correlations
    st.markdown('<div class="section-header">4. Feature Relationships & Correlations</div>', unsafe_allow_html=True)
    x_scatter = "Company_Name_Length" if "Company_Name_Length" in filtered_df.columns else (numeric_cols[0] if numeric_cols else "Name_Length")
    y_scatter = "Name_Length" if "Name_Length" in filtered_df.columns else (numeric_cols[1] if len(numeric_cols) > 1 else x_scatter)
    c9, c10 = st.columns(2)
    with c9:
        _render_figure(plot_scatter_chart(filtered_df, x_col=x_scatter, y_col=y_scatter, hue_col=primary_cat or "Asset_Class"))
    with c10:
        _render_figure(plot_heatmap(filtered_df, numeric_cols=numeric_cols))

    # Section 5: Data Cleaning Summary & Filtered Explorer
    st.markdown('<div class="section-header">5. Data Cleaning Summary & Filtered Records</div>', unsafe_allow_html=True)
    with st.expander("View Data Cleaning & Feature Engineering Report", expanded=False):
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Raw Rows", f"{cleaning_report['raw_rows']:,}")
        r2.metric("Footer / Blank Removed", f"{cleaning_report['footer_rows_removed'] + cleaning_report['blank_rows_removed']:,}")
        r3.metric("Duplicates Removed", f"{cleaning_report['duplicates_removed']:,}")
        r4.metric("Clean Rows × Columns", f"{cleaning_report['clean_rows']:,} × {cleaning_report['final_columns']}")

    st.dataframe(filtered_df.head(500), width="stretch", height=320)
    csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Filtered Data (CSV)",
        data=csv_bytes,
        file_name="nasdaq_filtered.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
