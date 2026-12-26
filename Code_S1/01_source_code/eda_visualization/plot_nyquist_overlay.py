"""Nyquist overlay plot (-Z_im vs Z_re) for all EIS spectra in a dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

from . import config, utils
from .config import setup_style


def plot_nyquist_overlay(df: pd.DataFrame, dataset_name: str, save: bool = True) -> dict:
    """Overlay every EIS spectrum as a Nyquist plot, coloured by cycle/capacity.

    Returns a stats dict (spectra count, frequency points per spectrum, ranges).
    """
    setup_style()

    # Colour variable: prefer cycle, fall back to capacity.
    color_col = None
    for c in ("cycle", "capacity"):
        if c in df.columns:
            s = pd.to_numeric(df[c].replace("/", np.nan), errors="coerce")
            if s.notna().any():
                color_col = c
                break

    spectra = list(utils.iter_spectra(df))
    n_spectra = len(spectra)
    nfreqs = [len(s[1]) for s in spectra] if spectra else [0]

    fig, ax = plt.subplots(figsize=config.FIGURE_SINGLE)

    if not spectra:
        ax.text(0.5, 0.5, "No spectra", ha="center", va="center", transform=ax.transAxes)
        return {}

    norm = None
    sm = None
    if color_col:
        vals = []
        for _, sub in spectra:
            v = pd.to_numeric(sub[color_col].replace("/", np.nan), errors="coerce")
            vals.append(v.iloc[0] if len(v) else np.nan)
        vals = np.asarray(vals, dtype=float)
        finite = vals[np.isfinite(vals)]
        if finite.size:
            norm = Normalize(vmin=finite.min(), vmax=finite.max())
            sm = ScalarMappable(norm=norm, cmap="viridis")

    for _, sub in spectra:
        zre = pd.to_numeric(sub["Z_re"].replace("/", np.nan), errors="coerce")
        zim = pd.to_numeric(sub["Z_im"].replace("/", np.nan), errors="coerce")
        neg_zim = -zim
        if color_col and norm is not None:
            v = pd.to_numeric(sub[color_col].replace("/", np.nan), errors="coerce")
            cval = v.iloc[0] if len(v) else np.nan
            color = plt.cm.viridis(norm(cval)) if np.isfinite(cval) else "gray"
            ax.plot(zre, neg_zim, color=color, alpha=0.4, lw=0.8)
        else:
            ax.plot(zre, neg_zim, color=config.CB_PALETTE[0], alpha=0.4, lw=0.8)

    # 45-degree Warburg reference line.
    lims = ax.get_xlim() + ax.get_ylim()
    xmin = max(0.0, float(np.nanmin([l for l in lims if np.isfinite(l)]) if any(np.isfinite(l) for l in lims) else 0))
    xmax = ax.get_xlim()[1]
    if np.isfinite(xmax) and xmax > 0:
        ax.plot([0, xmax], [0, xmax], ls="--", color=config.WARBURG_COLOR,
                lw=1.2, label="45° (Warburg reference)")

    # Direction annotation: high freq -> low freq.
    if spectra:
        sub0 = spectra[0][1]
        zre0 = pd.to_numeric(sub0["Z_re"].replace("/", np.nan), errors="coerce")
        zim0 = pd.to_numeric(sub0["Z_im"].replace("/", np.nan), errors="coerce")
        if len(zre0) > 1:
            ax.annotate("high freq", (zre0.iloc[0], -zim0.iloc[0]),
                        textcoords="offset points", xytext=(-8, 8), fontsize=config.ANNOTATION_SIZE)
            ax.annotate("low freq", (zre0.iloc[-1], -zim0.iloc[-1]),
                        textcoords="offset points", xytext=(8, -10), fontsize=config.ANNOTATION_SIZE)

    ax.set_xlabel("Z' (Real Impedance, Ω)")
    ax.set_ylabel("-Z'' (Negative Imaginary Impedance, Ω)")
    ax.set_title(f"{dataset_name} - Nyquist Plot Overlay")

    if sm is not None:
        cbar = fig.colorbar(sm, ax=ax)
        cbar.set_label(color_col)
    else:
        ax.legend(frameon=False, loc="best")

    if save:
        out = config.dataset_fig_dir(dataset_name) / "nyquist_overlay.png"
        fig.savefig(out, bbox_inches="tight", dpi=config.DPI)
        print(f"Saved {out}")
    plt.close(fig)

    stats = {
        "total_spectra": n_spectra,
        "freq_points_min": int(np.min(nfreqs)) if nfreqs else 0,
        "freq_points_max": int(np.max(nfreqs)) if nfreqs else 0,
        "freq_points_mean": float(np.mean(nfreqs)) if nfreqs else 0.0,
        "z_re_range": _range(df, "Z_re"),
        "z_im_range": _range(df, "Z_im"),
        "n_cells": int(df["cell_id"].nunique()) if "cell_id" in df.columns else 0,
        "spectra_per_cell": _spectra_per_cell(df, n_spectra),
    }
    _print_stats(dataset_name, stats)
    return stats


def _range(df: pd.DataFrame, col: str) -> tuple:
    s = pd.to_numeric(df[col].replace("/", np.nan), errors="coerce")
    return (float(s.min()), float(s.max())) if s.notna().any() else (np.nan, np.nan)


def _spectra_per_cell(df: pd.DataFrame, n_spectra: int) -> tuple:
    if "cell_id" not in df.columns:
        return (0, 0, 0.0)
    key_cols = utils.spectrum_key_columns(df)
    if not key_cols:
        return (n_spectra, n_spectra, float(n_spectra))
    counts = df.drop_duplicates(subset=key_cols).groupby("cell_id").size()
    return (int(counts.min()), int(counts.max()), float(counts.mean()))


def _print_stats(dataset_name: str, s: dict) -> None:
    print(f"\nDataset: {dataset_name}")
    print(f"Total spectra: {s['total_spectra']}")
    print(f"Frequency points per spectrum: min={s['freq_points_min']}, "
          f"max={s['freq_points_max']}, mean={s['freq_points_mean']:.1f}")
    print(f"Z_re range: [{s['z_re_range'][0]}, {s['z_re_range'][1]}] Ω")
    print(f"Z_im range: [{s['z_im_range'][0]}, {s['z_im_range'][1]}] Ω")
    print(f"Number of cells: {s['n_cells']}")
    print(f"Spectra per cell: min={s['spectra_per_cell'][0]}, "
          f"max={s['spectra_per_cell'][1]}, mean={s['spectra_per_cell'][2]:.1f}")
