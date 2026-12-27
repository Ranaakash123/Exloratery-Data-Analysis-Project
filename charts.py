"""Matplotlib and Seaborn visualization functions for the NASDAQ Dashboard."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# Consistent color theme across the entire dashboard
PALETTE = [
    "#0F766E",  # Deep Teal
    "#0284C7",  # Ocean Blue
    "#1E3A8A",  # Navy
    "#D97706",  # Amber
    "#7C3AED",  # Violet
    "#DC2626",  # Crimson
    "#059669",  # Emerald
    "#475569",  # Slate
]
PRIMARY_COLOR = "#0F766E"
SECONDARY_COLOR = "#0284C7"
ACCENT_COLOR = "#D97706"

sns.set_theme(
    style="whitegrid",
    palette=PALETTE,
    rc={
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    },
)


def _empty_figure(title: str, message: str = "No data matches the current filters.") -> plt.Figure:
    """Return a clean placeholder figure when filtered data is empty or insufficient."""
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        fontsize=11,
        color="#64748B",
        transform=ax.transAxes,
    )
    ax.set_title(title, pad=12, color="#0F172A")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    return fig


def plot_pie_chart(df: pd.DataFrame, col: str = "Asset_Class") -> plt.Figure:
    """1. Pie Chart: Proportional distribution of a categorical column."""
    title = f"Proportional Share by {col.replace('_', ' ')}"
    if df.empty or col not in df.columns:
        return _empty_figure(title)

    counts = df[col].value_counts()
    if len(counts) > 6:
        top = counts.iloc[:5]
        other = pd.Series({"Other": counts.iloc[5:].sum()})
        counts = pd.concat([top, other])

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    wedges, texts, autotexts = ax.pie(
        counts.values,
        labels=None,
        autopct=lambda p: f"{p:.1f}%" if p >= 3.0 else "",
        startangle=140,
        colors=PALETTE[: len(counts)],
        pctdistance=0.75,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
    )
    for autotext in autotexts:
        autotext.set_color("white")
        autotext.set_fontsize(9)
        autotext.set_fontweight("bold")

    ax.legend(
        wedges,
        [f"{k} ({v:,})" for k, v in counts.items()],
        title=col.replace("_", " "),
        loc="center left",
        bbox_to_anchor=(0.95, 0.5),
        frameon=False,
        fontsize=8.5,
    )
    ax.set_title(title, pad=12, color="#0F172A")
    fig.tight_layout()
    return fig


def plot_histogram(df: pd.DataFrame, col: str = "Name_Length") -> plt.Figure:
    """2. Histogram: Frequency distribution of a numerical column with mean & median."""
    title = f"Distribution of {col.replace('_', ' ')}"
    if df.empty or col not in df.columns:
        return _empty_figure(title)

    series = df[col].dropna()
    if series.empty:
        return _empty_figure(title)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    sns.histplot(series, bins=25, kde=True, color=PRIMARY_COLOR, edgecolor="white", alpha=0.8, ax=ax)

    mean_val = series.mean()
    median_val = series.median()
    ax.axvline(mean_val, color=ACCENT_COLOR, linestyle="--", linewidth=1.8, label=f"Mean: {mean_val:.1f}")
    ax.axvline(median_val, color="#DC2626", linestyle=":", linewidth=1.8, label=f"Median: {median_val:.1f}")

    ax.set_title(title, pad=10, color="#0F172A")
    ax.set_xlabel(col.replace("_", " "))
    ax.set_ylabel("Number of Securities")
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_line_chart(
    df: pd.DataFrame,
    seq_col: str = "Initial_Letter",
    metric_col: str = "Name_Length",
) -> plt.Figure:
    """3. Line Chart: Trend of average metric across alphabetical sequence (or date)."""
    title = f"Average {metric_col.replace('_', ' ')} Trend by {seq_col.replace('_', ' ')}"
    if df.empty or seq_col not in df.columns or metric_col not in df.columns:
        return _empty_figure(title)

    grouped = (
        df.groupby(seq_col, observed=True)[metric_col]
        .agg(["mean", "count"])
        .reset_index()
        .sort_values(seq_col)
    )
    if grouped.empty:
        return _empty_figure(title)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(
        grouped[seq_col].astype(str),
        grouped["mean"],
        marker="o",
        color=SECONDARY_COLOR,
        linewidth=2.2,
        markersize=5,
        label=f"Mean {metric_col.replace('_', ' ')}",
    )
    overall_mean = df[metric_col].mean()
    ax.axhline(
        overall_mean,
        color=ACCENT_COLOR,
        linestyle="--",
        linewidth=1.4,
        label=f"Overall Mean ({overall_mean:.1f})",
    )

    ax.set_title(title, pad=10, color="#0F172A")
    ax.set_xlabel(seq_col.replace("_", " "))
    ax.set_ylabel(f"Mean {metric_col.replace('_', ' ')}")
    if len(grouped) > 14:
        ax.tick_params(axis="x", rotation=0, labelsize=8)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_bar_chart(
    df: pd.DataFrame,
    cat_col: str = "Security_Type",
    val_col: str = "Name_Length",
) -> plt.Figure:
    """4. Bar Chart: Comparison of average numerical value across categories."""
    title = f"Average {val_col.replace('_', ' ')} by {cat_col.replace('_', ' ')}"
    if df.empty or cat_col not in df.columns or val_col not in df.columns:
        return _empty_figure(title)

    agg = (
        df.groupby(cat_col, observed=True)[val_col]
        .mean()
        .sort_values(ascending=True)
        .tail(10)
    )
    if agg.empty:
        return _empty_figure(title)

    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    bars = ax.barh(agg.index.astype(str), agg.values, color=PRIMARY_COLOR, edgecolor="white")
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + (agg.max() * 0.015),
            bar.get_y() + bar.get_height() / 2,
            f"{width:.1f}",
            va="center",
            ha="left",
            fontsize=8.5,
            color="#334155",
        )

    ax.set_xlim(0, agg.max() * 1.15)
    ax.set_title(title, pad=10, color="#0F172A")
    ax.set_xlabel(f"Mean {val_col.replace('_', ' ')}")
    ax.set_ylabel(cat_col.replace("_", " "))
    fig.tight_layout()
    return fig


def plot_scatter_chart(
    df: pd.DataFrame,
    x_col: str = "Company_Name_Length",
    y_col: str = "Name_Length",
    hue_col: str = "Asset_Class",
) -> plt.Figure:
    """5. Scatter Plot: Relationship between two numerical variables."""
    title = f"{y_col.replace('_', ' ')} vs {x_col.replace('_', ' ')}"
    if df.empty or x_col not in df.columns or y_col not in df.columns:
        return _empty_figure(title)

    plot_df = df.sample(n=min(len(df), 1500), random_state=42) if len(df) > 1500 else df
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    hue_arg = hue_col if hue_col in plot_df.columns else None
    sns.scatterplot(
        data=plot_df,
        x=x_col,
        y=y_col,
        hue=hue_arg,
        palette=PALETTE[: plot_df[hue_arg].nunique()] if hue_arg else None,
        alpha=0.65,
        s=32,
        edgecolor="white",
        linewidth=0.3,
        ax=ax,
    )
    ax.set_title(title, pad=10, color="#0F172A")
    ax.set_xlabel(x_col.replace("_", " "))
    ax.set_ylabel(y_col.replace("_", " "))
    if hue_arg:
        ax.legend(title=hue_arg.replace("_", " "), fontsize=8, title_fontsize=8.5, frameon=True)
    fig.tight_layout()
    return fig


def plot_box_plot(
    df: pd.DataFrame,
    cat_col: str = "Security_Type",
    val_col: str = "Name_Length",
) -> plt.Figure:
    """6. Box Plot: Spread, median, and outliers across categories."""
    title = f"{val_col.replace('_', ' ')} Spread & Outliers by {cat_col.replace('_', ' ')}"
    if df.empty or cat_col not in df.columns or val_col not in df.columns:
        return _empty_figure(title)

    top_cats = df[cat_col].value_counts().head(7).index.tolist()
    plot_df = df[df[cat_col].isin(top_cats)]
    if plot_df.empty:
        return _empty_figure(title)

    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    sns.boxplot(
        data=plot_df,
        y=cat_col,
        x=val_col,
        order=top_cats,
        hue=cat_col,
        palette=PALETTE[: len(top_cats)],
        legend=False,
        fliersize=3,
        ax=ax,
    )
    ax.set_title(title, pad=10, color="#0F172A")
    ax.set_xlabel(val_col.replace("_", " "))
    ax.set_ylabel(cat_col.replace("_", " "))
    fig.tight_layout()
    return fig


def plot_heatmap(df: pd.DataFrame, numeric_cols: list[str] | None = None) -> plt.Figure:
    """7. Heatmap: Correlation matrix of numerical features."""
    title = "Correlation Matrix of Numerical Features"
    if df.empty:
        return _empty_figure(title)

    if numeric_cols is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    valid_cols = [c for c in numeric_cols if c in df.columns and df[c].nunique() > 1]
    if len(valid_cols) < 2:
        return _empty_figure(title, "At least 2 varying numerical columns are required.")

    corr = df[valid_cols].corr()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="Teal",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    ) if "Teal" in plt.colormaps() else sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_xticklabels([c.replace("_", " ") for c in corr.columns], rotation=25, ha="right", fontsize=8.5)
    ax.set_yticklabels([c.replace("_", " ") for c in corr.index], rotation=0, fontsize=8.5)
    ax.set_title(title, pad=12, color="#0F172A")
    fig.tight_layout()
    return fig


def plot_area_chart(df: pd.DataFrame, seq_col: str = "Initial_Letter") -> plt.Figure:
    """8. Area Chart: Cumulative listing count across alphabetical sequence."""
    title = f"Cumulative Security Listings by {seq_col.replace('_', ' ')}"
    if df.empty or seq_col not in df.columns:
        return _empty_figure(title)

    counts = df[seq_col].value_counts().sort_index()
    if counts.empty:
        return _empty_figure(title)
    cumulative = counts.cumsum()

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    x_vals = cumulative.index.astype(str)
    ax.fill_between(x_vals, cumulative.values, color=PRIMARY_COLOR, alpha=0.25)
    ax.plot(x_vals, cumulative.values, color=PRIMARY_COLOR, linewidth=2.2, marker="o", markersize=4, label="Cumulative Count")

    ax.set_title(title, pad=10, color="#0F172A")
    ax.set_xlabel(seq_col.replace("_", " "))
    ax.set_ylabel("Cumulative Securities")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_count_plot(df: pd.DataFrame, cat_col: str = "Security_Type") -> plt.Figure:
    """9. Count Plot: Frequency of categorical values."""
    title = f"Frequency Count by {cat_col.replace('_', ' ')}"
    if df.empty or cat_col not in df.columns:
        return _empty_figure(title)

    order = df[cat_col].value_counts().head(10).index.tolist()
    plot_df = df[df[cat_col].isin(order)]
    if plot_df.empty:
        return _empty_figure(title)

    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    sns.countplot(
        data=plot_df,
        y=cat_col,
        order=order,
        hue=cat_col,
        palette=PALETTE[: len(order)] if len(order) <= len(PALETTE) else "viridis",
        legend=False,
        ax=ax,
    )
    total = len(df)
    for patch in ax.patches:
        count = int(patch.get_width())
        pct = (count / total * 100.0) if total > 0 else 0.0
        ax.text(
            count + (max(1, df[cat_col].value_counts().iloc[0]) * 0.015),
            patch.get_y() + patch.get_height() / 2,
            f"{count:,} ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.5,
            color="#334155",
        )

    ax.set_xlim(0, df[cat_col].value_counts().iloc[0] * 1.22)
    ax.set_title(title, pad=10, color="#0F172A")
    ax.set_xlabel("Number of Securities")
    ax.set_ylabel(cat_col.replace("_", " "))
    fig.tight_layout()
    return fig


def plot_violin_plot(
    df: pd.DataFrame,
    cat_col: str = "Asset_Class",
    val_col: str = "Word_Count",
) -> plt.Figure:
    """10. Violin Plot: Distribution and probability density across categories."""
    title = f"{val_col.replace('_', ' ')} Density by {cat_col.replace('_', ' ')}"
    if df.empty or cat_col not in df.columns or val_col not in df.columns:
        return _empty_figure(title)

    top_cats = df[cat_col].value_counts().head(6).index.tolist()
    plot_df = df[df[cat_col].isin(top_cats)]
    if plot_df.empty or plot_df[val_col].nunique() < 2:
        return _empty_figure(title, "Insufficient variation to render violin density.")

    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    sns.violinplot(
        data=plot_df,
        x=cat_col,
        y=val_col,
        order=top_cats,
        hue=cat_col,
        palette=PALETTE[: len(top_cats)],
        legend=False,
        inner="quartile",
        cut=0,
        ax=ax,
    )
    ax.set_title(title, pad=10, color="#0F172A")
    ax.set_xlabel(cat_col.replace("_", " "))
    ax.set_ylabel(val_col.replace("_", " "))
    ax.tick_params(axis="x", rotation=18)
    fig.tight_layout()
    return fig
