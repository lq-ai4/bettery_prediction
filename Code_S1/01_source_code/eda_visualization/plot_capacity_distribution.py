"""Capacity distribution histogram (with KDE and summary statistics)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from . import config, utils
from .config import setup_style


def plot_capacity_distribution(df: pd.DataFrame, dataset_name: str, save: bool = True) -> dict:
    """Plot the capacity distribution for one dataset and return its statistics."""
    setup_style()
    cap = utils.capacity_series(df)
    stats = utils.describe_capacity(df)

    if cap.empty:
        print(f"[capacity_distribution] {dataset_name}: no capacity data (skip).")
        return stats

    fig, ax = plt.subplots(figsize=config.FIGURE_SINGLE)
    bins = utils.freedman_diaconis_bins(cap.to_numpy())

    ax.hist(cap, bins=bins, density=True, color=config.CB_PALETTE[0],
            alpha=0.45, edgecolor="white", label="Histogram")
    # KDE overlay
    from scipy.stats import gaussian_kde
    xs = np.linspace(cap.min(), cap.max(), 500)
    kde = gaussian_kde(cap)
    ax.plot(xs, kde(xs), color=config.CB_PALETTE[3], lw=2, label="KDE")

    for val, color, lbl in [
        (stats["mean"], config.EOL_COLOR, "Mean"),
        (stats["median"], config.KNEE_COLOR, "Median"),
    ]:
        if np.isfinite(val):
            ax.axvline(val, color=color, ls="--", lw=1.5)
            ax.text(val, ax.get_ylim()[1] * 0.95, f"{lbl}={val:.3f}",
                    rotation=90, va="top", ha="right", color=color,
                    fontsize=config.ANNOTATION_SIZE)

    ax.set_xlabel("Capacity (Ah)")
    ax.set_ylabel("Density")
    ax.set_title(f"{dataset_name} - Capacity Distribution")
    ax.legend(frameon=False)

    if save:
        out = config.dataset_fig_dir(dataset_name) / "capacity_distribution.png"
        fig.savefig(out, bbox_inches="tight", dpi=config.DPI)
        print(f"Saved {out}")
    plt.close(fig)

    _print_stats(dataset_name, stats)
    return stats


def _print_stats(dataset_name: str, s: dict) -> None:
    print(f"\nDataset: {dataset_name}")
    print(f"Number of unique cells: {s['n_unique_cells']}")
    print(f"Capacity mean: {s['mean']:.3f} Ah")
    print(f"Capacity median: {s['median']:.3f} Ah")
    print(f"Capacity std: {s['std']:.3f} Ah")
    print(f"Capacity min: {s['min']:.3f} Ah")
    print(f"Capacity max: {s['max']:.3f} Ah")
    print(f"Skewness: {s['skewness']:.3f}")
    print(f"Kurtosis: {s['kurtosis']:.3f}")
