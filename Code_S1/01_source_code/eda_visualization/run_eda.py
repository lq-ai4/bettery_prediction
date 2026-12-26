"""Main EDA entry point + cross-dataset summary comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from . import config, utils
from .config import setup_style
from .plot_capacity_distribution import plot_capacity_distribution
from .plot_nyquist_overlay import plot_nyquist_overlay
from .plot_capacity_degradation import plot_capacity_degradation, analyze_cell


def generate_summary_comparison(datasets: dict[str, pd.DataFrame]) -> dict:
    """Generate cross-dataset summary figures and tables."""
    setup_style()

    # ---- 4.1 capacity distribution comparison (box / violin) -------------- #
    series = {}
    for name, df in datasets.items():
        cap = utils.capacity_series(df)
        if not cap.empty:
            series[name] = cap
    if series:
        fig, ax = plt.subplots(figsize=(max(6, 2.0 * len(series)), 6))
        data = [series[n].to_numpy() for n in series]
        bp = ax.boxplot(data, labels=list(series.keys()), patch_artist=True,
                        showfliers=False)
        for patch, name in zip(bp["boxes"], series):
            patch.set_facecolor(config.CB_PALETTE[0])
            patch.set_alpha(0.5)
        ax.set_ylabel("Capacity (Ah)")
        ax.set_title("Capacity Distribution Comparison")
        out = config.summary_fig_dir() / "capacity_distribution_comparison.png"
        fig.savefig(out, bbox_inches="tight", dpi=config.DPI)
        print(f"Saved {out}")
        plt.close(fig)

    # ---- 4.2 degradation rate comparison ---------------------------------- #
    rate_rows = []
    for name, df in datasets.items():
        if "cell_id" not in df.columns:
            continue
        for cell in sorted(df["cell_id"].dropna().unique()):
            sub = utils.first_cycle_of_cell(df, cell)
            if sub.empty or len(sub) < 2:
                continue
            res = analyze_cell(sub["cycle"].to_numpy(), sub["capacity"].to_numpy())
            rate_rows.append({
                "dataset": name,
                "cell_id": cell,
                "slope_before_Ah_per_cycle": res["slope_before"],
                "slope_after_Ah_per_cycle": res["slope_after"],
                "knee_detected": res["knee_detected"],
            })
    rate_df = pd.DataFrame(rate_rows)

    if not rate_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
        for ax, col, title in [
            (axes[0], "slope_before_Ah_per_cycle", "Degradation rate before knee"),
            (axes[1], "slope_after_Ah_per_cycle", "Degradation rate after knee"),
        ]:
            per = [rate_df[rate_df["dataset"] == d][col].dropna().to_numpy()
                   for d in rate_df["dataset"].unique()]
            labels = rate_df["dataset"].unique()
            ax.boxplot(per, labels=labels, patch_artist=True)
            ax.set_title(title)
            ax.set_ylabel("Rate (Ah/cycle)")
            ax.tick_params(axis="x", rotation=30)
        fig.suptitle("Degradation Rate Comparison")
        out = config.summary_fig_dir() / "degradation_rate_comparison.png"
        fig.savefig(out, bbox_inches="tight", dpi=config.DPI)
        print(f"Saved {out}")
        plt.close(fig)

    # ---- 4.3 EOL + knee summary table ------------------------------------- #
    summary_rows = []
    for name, df in datasets.items():
        if "cell_id" not in df.columns:
            continue
        cells = sorted(df["cell_id"].dropna().unique())
        eol_reached = 0
        knee_before = 0
        knee_after = 0
        knee_total = 0
        n = 0
        for cell in cells:
            sub = utils.first_cycle_of_cell(df, cell)
            if sub.empty:
                continue
            n += 1
            res = analyze_cell(sub["cycle"].to_numpy(), sub["capacity"].to_numpy())
            if res["eol_reached"]:
                eol_reached += 1
            if res["knee_detected"] and np.isfinite(res["knee_to_eol_gap"]):
                knee_total += 1
                if res["knee_to_eol_gap"] >= 0:
                    knee_before += 1
                else:
                    knee_after += 1
        summary_rows.append({
            "dataset": name,
            "n_cells": n,
            "n_eol_reached": eol_reached,
            "eol_reached_ratio": eol_reached / n if n else np.nan,
            "n_knee": knee_total,
            "knee_before_eol": knee_before,
            "knee_after_eol": knee_after,
        })
    summary_df = pd.DataFrame(summary_rows)
    out = config.summary_fig_dir() / "eol_knee_summary.csv"
    summary_df.to_csv(out, index=False)
    print(f"Saved {out}")
    print("\n=== EOL / Knee summary ===")
    print(summary_df.to_string(index=False))

    return {"rate": rate_df, "eol_knee": summary_df}


def main() -> None:
    """Load all datasets, run per-dataset EDA, then cross-dataset summary."""
    from ..dataset_loader import load_all_datasets

    setup_style()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Stage 1: loading datasets ===")
    datasets: dict[str, pd.DataFrame] = {}
    for key, root in config.DATA_ROOTS.items():
        try:
            datasets[key] = load_all_datasets({key: root})[key]
            print(f"  loaded {key}: {datasets[key].shape}")
        except Exception as exc:  # noqa: BLE001 - report and continue
            print(f"  [SKIP] {key}: {exc}")

    if not datasets:
        print("No datasets loaded; set DATA_ROOTS in eda_visualization/config.py.")
        return

    print("\n=== Stage 2: per-dataset EDA ===")
    for name, df in datasets.items():
        print(f"\n{'='*60}\nProcessing: {name}\n{'='*60}")
        try:
            plot_capacity_distribution(df, name)
        except Exception as exc:  # noqa: BLE001
            print(f"  [capacity_distribution] failed: {exc}")
        try:
            plot_nyquist_overlay(df, name)
        except Exception as exc:  # noqa: BLE001
            print(f"  [nyquist] failed: {exc}")
        try:
            plot_capacity_degradation(df, name)
        except Exception as exc:  # noqa: BLE001
            print(f"  [degradation] failed: {exc}")

    print("\n=== Stage 3: cross-dataset summary ===")
    generate_summary_comparison(datasets)


if __name__ == "__main__":
    main()
