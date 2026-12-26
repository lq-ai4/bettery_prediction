"""Shared helpers for EDA: spectrum iteration, capacity extraction, statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def freedman_diaconis_bins(data: np.ndarray) -> int:
    """Return the number of histogram bins per the Freedman-Diaconis rule."""
    data = np.asarray(data, dtype=float)
    data = data[np.isfinite(data)]
    if data.size < 2:
        return 10
    iqr = np.subtract(*np.percentile(data, [75, 25]))
    if iqr == 0:
        return 20
    bin_width = 2 * iqr / (data.size ** (1 / 3))
    span = data.max() - data.min()
    if span == 0:
        return 20
    n_bins = int(np.ceil(span / bin_width))
    return int(np.clip(n_bins, 5, 60))


def spectrum_key_columns(df: pd.DataFrame) -> list[str]:
    """Return the columns that uniquely identify one EIS spectrum (long format)."""
    cols: list[str] = []
    if "cell_id" in df.columns and df["cell_id"].notna().any():
        cols.append("cell_id")
    for c in ("cycle", "soc", "temperature", "days"):
        if c in df.columns:
            s = pd.to_numeric(df[c], errors="coerce")
            if s.notna().any():
                cols.append(c)
    # Fall back to cell_id only if nothing else found.
    if not cols and "cell_id" in df.columns:
        cols = ["cell_id"]
    return cols


def iter_spectra(df: pd.DataFrame):
    """Yield ``(key, spectrum_df)`` for every EIS spectrum in a long table.

    ``spectrum_df`` is sorted by descending frequency (high -> low).
    """
    key_cols = spectrum_key_columns(df)
    if not key_cols:
        yield ((), df)
        return
    for key, sub in df.groupby(key_cols, dropna=False):
        sub = sub.copy()
        if "freq" in sub.columns:
            sub = sub.sort_values("freq", ascending=False)
            # Collapse exact-duplicate frequency points (e.g. the same spectrum
            # stored twice in the Stanford OSF archive under different folders).
            sub = sub.drop_duplicates(subset=["freq"], keep="first")
        yield key, sub


def capacity_by_cell_cycle(df: pd.DataFrame) -> pd.DataFrame:
    """Return one capacity value per ``(cell_id, cycle)`` (deduplicated)."""
    cols = ["cell_id"]
    if "cycle" in df.columns:
        cols.append("cycle")
    if "capacity" not in df.columns:
        return pd.DataFrame(columns=cols + ["capacity"])
    cap = pd.to_numeric(df["capacity"].replace("/", np.nan), errors="coerce")
    sub = df[cols].copy()
    sub["capacity"] = cap
    sub = sub.dropna(subset=["capacity"])
    sub = sub.drop_duplicates(subset=cols)
    return sub


def capacity_series(df: pd.DataFrame) -> pd.Series:
    """Unique capacity values across all cells/cycles (drop NaN and '/')."""
    cap = capacity_by_cell_cycle(df)["capacity"]
    return pd.to_numeric(cap, errors="coerce").dropna()


def describe_capacity(df: pd.DataFrame) -> dict:
    """Compute capacity statistics over unique (cell, cycle) values."""
    cap = capacity_series(df)
    if cap.empty:
        return {
            "n_unique_cells": 0,
            "mean": np.nan, "median": np.nan, "std": np.nan,
            "min": np.nan, "max": np.nan,
            "skewness": np.nan, "kurtosis": np.nan,
        }
    return {
        "n_unique_cells": int(df["cell_id"].nunique()) if "cell_id" in df.columns else 0,
        "mean": float(cap.mean()),
        "median": float(cap.median()),
        "std": float(cap.std(ddof=1)) if cap.size > 1 else 0.0,
        "min": float(cap.min()),
        "max": float(cap.max()),
        "skewness": float(stats.skew(cap)),
        "kurtosis": float(stats.kurtosis(cap)),
    }


def first_cycle_of_cell(df: pd.DataFrame, cell_id) -> pd.DataFrame:
    """Return the capacity-vs-cycle curve of one cell (sorted, deduplicated)."""
    if "cell_id" not in df.columns:
        return pd.DataFrame()
    sub = df[df["cell_id"] == cell_id]
    cap = pd.to_numeric(sub["capacity"].replace("/", np.nan), errors="coerce")
    out = pd.DataFrame({"capacity": cap})
    if "cycle" in sub.columns:
        cyc = pd.to_numeric(sub["cycle"], errors="coerce")
        out["cycle"] = cyc
    else:
        out["cycle"] = np.arange(len(out))
    out = out.dropna(subset=["capacity", "cycle"])
    out = out.drop_duplicates(subset=["cycle"]).sort_values("cycle").reset_index(drop=True)
    return out
