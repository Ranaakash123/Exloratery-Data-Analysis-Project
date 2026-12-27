"""Data loading, cleaning, feature engineering, and filtering utilities."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "data" / "nasdaq-listed (1).csv"


def _classify_security_type(name: str, descriptor: str) -> str:
    """Classify a NASDAQ security into a standardized instrument type."""
    text = f"{name} {descriptor}".lower()
    desc = descriptor.lower()

    if "warrant" in desc or re.search(r"\bwarrants?\b", text):
        return "Warrant"
    if "rights" in desc or re.search(r"\brights?\b", text):
        return "Rights"
    if "unit" in desc or re.search(r"\bunits?\b", text):
        return "Unit"
    if "etf" in text or "exchange traded fund" in text:
        return "ETF"
    if "american depositary" in text or "american depository" in text or "adr" in desc or "ads" in desc:
        return "ADR / ADS"
    if "preferred" in text or "depositary shares" in desc:
        return "Preferred Stock"
    if "common stock" in desc or "common share" in desc:
        return "Common Stock"
    if "ordinary share" in desc or "ordinary stock" in desc:
        return "Ordinary Shares"
    if any(kw in text for kw in ("etn", "trust", "fund", "note", "debenture", "bond")):
        return "ETN / Fund / Trust"
    return "Other"


def _classify_asset_class(sec_type: str) -> str:
    """Map detailed security types into broad asset classes."""
    mapping = {
        "Common Stock": "Equity",
        "Ordinary Shares": "Equity",
        "ETF": "ETF & Funds",
        "ETN / Fund / Trust": "ETF & Funds",
        "Warrant": "SPAC & Derivatives",
        "Unit": "SPAC & Derivatives",
        "Rights": "SPAC & Derivatives",
        "ADR / ADS": "Depositary Receipt",
        "Preferred Stock": "Preferred & Fixed Income",
    }
    return mapping.get(sec_type, "Other")


def _classify_leverage(name: str) -> str:
    """Identify leveraged or inverse ETF/ETN strategies from the security name."""
    lower = name.lower()
    if any(kw in lower for kw in ("bear", "inverse", "short", "-1x", "-2x", "-3x")):
        return "Inverse / Bear"
    if any(kw in lower for kw in ("2x", "3x", "ultra", "leveraged", "bull", "daily target")):
        return "Leveraged (2x/3x)"
    return "Standard"


def _classify_suffix(symbol: str) -> str:
    """Interpret NASDAQ 5th-letter ticker suffixes."""
    if len(symbol) <= 4:
        return "Standard (1-4 chars)"
    fifth = symbol[4]
    suffix_map = {
        "W": "Warrant (W)",
        "U": "Unit (U)",
        "R": "Rights (R)",
        "P": "Preferred (P)",
        "F": "Foreign (F)",
        "Y": "ADR (Y)",
    }
    return suffix_map.get(fifth, "Other 5th-Letter")


def load_and_clean_data(
    filepath: str | Path = DEFAULT_DATA_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the CSV dataset, clean messy rows, and engineer analytical features.

    Designed primarily for ``nasdaq-listed (1).csv`` while remaining extensible
    if another CSV with extra columns is placed in ``data/``.
    """
    path = Path(filepath)
    raw_df = pd.read_csv(path, dtype=str, keep_default_na=False)
    raw_rows = len(raw_df)
    raw_cols = len(raw_df.columns)

    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    # Trim whitespace across all string columns
    whitespace_changes = 0
    for col in df.columns:
        stripped = df[col].astype(str).str.strip()
        whitespace_changes += int((stripped != df[col].astype(str)).sum())
        df[col] = stripped

    # Remove completely blank rows
    non_empty_mask = df.replace("", np.nan).notna().any(axis=1)
    blank_rows_removed = int((~non_empty_mask).sum())
    df = df.loc[non_empty_mask].copy()

    # Remove NASDAQ file-creation footer/metadata rows or rows without a valid primary key
    footer_rows_removed = 0
    if "Symbol" in df.columns and "Security Name" in df.columns:
        footer_mask = (
            df["Symbol"].str.startswith("File Creation Time", na=False)
            | (df["Symbol"] == "")
            | (df["Security Name"] == "")
        )
        footer_rows_removed = int(footer_mask.sum())
        df = df.loc[~footer_mask].copy()

        # Standardize ticker casing
        df["Symbol"] = df["Symbol"].str.upper()

        # Deduplicate by Symbol
        before_dedup = len(df)
        df = df.drop_duplicates(subset=["Symbol"], keep="first").copy()
        duplicates_removed = before_dedup - len(df)
    else:
        before_dedup = len(df)
        df = df.drop_duplicates().copy()
        duplicates_removed = before_dedup - len(df)

    df = df.reset_index(drop=True)

    # Feature engineering for NASDAQ-listed schema
    if "Symbol" in df.columns and "Security Name" in df.columns:
        parts = df["Security Name"].str.split(" - ", n=1, expand=True)
        df["Company_Name"] = parts[0].str.strip()
        df["Security_Descriptor"] = (
            parts[1].fillna("Unspecified").str.strip() if parts.shape[1] > 1 else "Unspecified"
        )

        df["Security_Type"] = [
            _classify_security_type(name, desc)
            for name, desc in zip(df["Security Name"], df["Security_Descriptor"])
        ]
        df["Asset_Class"] = df["Security_Type"].map(_classify_asset_class)
        df["Is_ETF"] = np.where(df["Security_Type"] == "ETF", "Yes", "No")
        df["Is_SPAC_Related"] = np.where(
            df["Security Name"].str.contains("Acquisition", case=False, na=False)
            | df["Security_Type"].isin(["Warrant", "Unit", "Rights"]),
            "Yes",
            "No",
        )
        df["Leverage_Strategy"] = df["Security Name"].map(_classify_leverage)
        df["Share_Class_Suffix"] = df["Symbol"].map(_classify_suffix)

        df["Ticker_Length"] = df["Symbol"].str.len().astype(int)
        df["Name_Length"] = df["Security Name"].str.len().astype(int)
        df["Company_Name_Length"] = df["Company_Name"].str.len().astype(int)
        df["Word_Count"] = df["Security Name"].str.split().str.len().astype(int)
        df["Initial_Letter"] = df["Symbol"].str[0].str.upper()
        df["Listing_Sequence"] = np.arange(1, len(df) + 1, dtype=int)

    # Auto-detect any extra numeric or datetime columns if a different dataset is dropped in
    for col in df.columns:
        if col in {"Symbol", "Security Name", "Company_Name", "Security_Descriptor"}:
            continue
        if df[col].dtype == object:
            numeric_try = pd.to_numeric(df[col], errors="coerce")
            if numeric_try.notna().mean() > 0.85:
                df[col] = numeric_try
                continue
            if any(k in col.lower() for k in ("date", "time", "year")):
                dt_try = pd.to_datetime(df[col], errors="coerce")
                if dt_try.notna().mean() > 0.85:
                    df[col] = dt_try

    cleaning_report: dict[str, Any] = {
        "file_name": path.name,
        "raw_rows": raw_rows,
        "raw_columns": raw_cols,
        "blank_rows_removed": blank_rows_removed,
        "footer_rows_removed": footer_rows_removed,
        "duplicates_removed": duplicates_removed,
        "whitespace_trimmed": whitespace_changes,
        "clean_rows": len(df),
        "final_columns": len(df.columns),
        "missing_values_after": int(df.isna().sum().sum()),
    }
    return df, cleaning_report


def get_column_types(df: pd.DataFrame) -> dict[str, list[str]]:
    """Return numeric, categorical, and datetime column names for dynamic UI/charts."""
    datetime_cols = df.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns.tolist()
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [
        col
        for col in df.columns
        if col not in numeric_cols
        and col not in datetime_cols
        and df[col].nunique(dropna=True) <= 50
    ]
    return {
        "numeric": numeric_cols,
        "categorical": categorical_cols,
        "datetime": datetime_cols,
    }


def apply_filters(
    df: pd.DataFrame,
    *,
    category_col: str | None = None,
    selected_categories: list[str] | None = None,
    multiselect_col: str | None = None,
    selected_multiselect: list[str] | None = None,
    numeric_col: str | None = None,
    numeric_range: tuple[float, float] | None = None,
    sequence_col: str | None = None,
    sequence_range: tuple[int, int] | None = None,
    datetime_col: str | None = None,
    date_range: tuple[pd.Timestamp, pd.Timestamp] | None = None,
    search_query: str = "",
) -> pd.DataFrame:
    """Apply all linked dashboard filters simultaneously and return the filtered DataFrame."""
    filtered = df.copy()

    if category_col and selected_categories and category_col in filtered.columns:
        filtered = filtered[filtered[category_col].isin(selected_categories)]

    if multiselect_col and selected_multiselect and multiselect_col in filtered.columns:
        filtered = filtered[filtered[multiselect_col].isin(selected_multiselect)]

    if numeric_col and numeric_range is not None and numeric_col in filtered.columns:
        low, high = numeric_range
        filtered = filtered[(filtered[numeric_col] >= low) & (filtered[numeric_col] <= high)]

    if sequence_col and sequence_range is not None and sequence_col in filtered.columns:
        s_low, s_high = sequence_range
        filtered = filtered[(filtered[sequence_col] >= s_low) & (filtered[sequence_col] <= s_high)]

    if datetime_col and date_range is not None and datetime_col in filtered.columns:
        d_start, d_end = date_range
        filtered = filtered[(filtered[datetime_col] >= d_start) & (filtered[datetime_col] <= d_end)]

    if search_query and search_query.strip():
        q = search_query.strip().lower()
        text_cols = filtered.select_dtypes(include=["object", "string"]).columns
        if len(text_cols) > 0:
            mask = pd.Series(False, index=filtered.index)
            for col in text_cols:
                mask = mask | filtered[col].astype(str).str.lower().str.contains(q, regex=False, na=False)
            filtered = filtered[mask]

    return filtered.reset_index(drop=True)


def compute_kpis(df: pd.DataFrame, total_universe: int) -> dict[str, Any]:
    """Calculate top-level KPI summary metrics for the filtered dataset."""
    count = len(df)
    pct_universe = (count / total_universe * 100.0) if total_universe > 0 else 0.0

    if count == 0:
        return {
            "total_records": 0,
            "pct_universe": 0.0,
            "avg_name_len": 0.0,
            "avg_ticker_len": 0.0,
            "max_name_len": 0,
            "min_name_len": 0,
            "etf_count": 0,
            "etf_share": 0.0,
            "top_security_type": "N/A",
        }

    avg_name_len = float(df["Name_Length"].mean()) if "Name_Length" in df.columns else 0.0
    avg_ticker_len = float(df["Ticker_Length"].mean()) if "Ticker_Length" in df.columns else 0.0
    max_name_len = int(df["Name_Length"].max()) if "Name_Length" in df.columns else 0
    min_name_len = int(df["Name_Length"].min()) if "Name_Length" in df.columns else 0
    etf_count = int((df["Is_ETF"] == "Yes").sum()) if "Is_ETF" in df.columns else 0
    etf_share = (etf_count / count * 100.0) if count > 0 else 0.0
    top_sec_type = (
        str(df["Security_Type"].mode().iloc[0])
        if "Security_Type" in df.columns and not df["Security_Type"].mode().empty
        else "N/A"
    )

    return {
        "total_records": count,
        "pct_universe": pct_universe,
        "avg_name_len": avg_name_len,
        "avg_ticker_len": avg_ticker_len,
        "max_name_len": max_name_len,
        "min_name_len": min_name_len,
        "etf_count": etf_count,
        "etf_share": etf_share,
        "top_security_type": top_sec_type,
    }
