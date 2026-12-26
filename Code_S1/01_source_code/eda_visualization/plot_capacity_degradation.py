"""Capacity degradation curves with EOL (80 % SOH) and knee-point annotations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from . import config, utils
from .config import setup_style
from . import eol_analysis, knee_point_detection as kpd


def analyze_cell(cycles, capacities) -> dict:
    """Run EOL + knee-point analysis on one cell's fade curve.

    Returns a dict suitable for the knee_point_analysis.csv and console report.
    """
    cycles = np.asarray(cycles, dtype=float).ravel()
    caps = np.asarray(capacities, dtype=float).ravel()
    mask = np.isfinite(cycles) & np.isfinite(caps)
    cycles, caps = cycles[mask], caps[mask]
    order = np.argsort(cycles)
    cycles, caps = cycles[order], caps[order]

    eol = eol_analysis.compute_eol(cycles, caps)

    # Knee detection (both methods); reliability checks.
    kw = kpd.detect_knee_point_bacon_watts(cycles, caps)
    kc = kpd.detect_knee_point_max_curvature(cycles, caps)

    enough = len(caps) >= kpd.MIN_POINTS
    kw_ok = kw["converged"] and enough and kpd.reliability_check(kw["knee_cycle"], cycles)
    kc_ok = enough and kpd.reliability_check(kc["knee_cycle"], cycles)

    knee_cycle = None
    knee_capacity = None
    method = None
    slope_before = np.nan
    slope_after = np.nan
    if kw_ok:
        knee_cycle, knee_capacity = kw["knee_cycle"], kw["knee_capacity"]
        slope_before, slope_after = kw["slope_before"], kw["slope_after"]
        method = "Bacon-Watts"
    elif kc_ok:
        knee_cycle, knee_capacity = kc["knee_cycle"], kc["knee_capacity"]
        method = "Max-curvature"

    # Agreement between the two methods (within 10 cycles).
    agreement = None
    if kw["knee_cycle"] is not None and kc["knee_cycle"] is not None:
        agreement = abs(kw["knee_cycle"] - kc["knee_cycle"]) < 10

    # knee-to-EOL gap (positive = knee before EOL, negative = knee after EOL)
    gap = np.nan
    if knee_cycle is not None and eol["eol_cycle"] is not None:
        gap = eol["eol_cycle"] - knee_cycle

    deg_type = kpd.classify_degradation(slope_before, slope_after, knee_cycle is not None)

    return {
        "n_points": len(caps),
        "enough_data": enough,
        "nominal_capacity": eol["nominal"],
        "eol_threshold": eol["eol_threshold"],
        "eol_cycle": eol["eol_cycle"],
        "eol_reached": eol["eol_reached"],
        "last_capacity": eol["last_capacity"],
        "soh_last": eol["soh_last"],
        "knee_detected": knee_cycle is not None,
        "method": method,
        "bacon_watts_cycle": kw["knee_cycle"],
        "bacon_watts_capacity": kw["knee_capacity"],
        "max_curvature_cycle": kc["knee_cycle"],
        "max_curvature_capacity": kc["knee_capacity"],
        "agreement": agreement,
        "knee_cycle": knee_cycle,
        "knee_capacity": knee_capacity,
        "slope_before": slope_before,
        "slope_after": slope_after,
        "degradation_type": deg_type,
        "knee_to_eol_gap": gap,
        "cycles": cycles,
        "capacities": caps,
    }


def _plot_one_cell(ax, cell_id, res: dict) -> None:
    cyc, cap = res["cycles"], res["capacities"]
    if len(cyc) == 0:
        return
    ax.plot(cyc, cap, "o-", markersize=3.5, lw=1.2, color=config.CB_PALETTE[0])
    ax.set_title(f"Cell {cell_id}")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("Capacity (Ah)")

    # EOL line + crossing marker
    if np.isfinite(res["eol_threshold"]):
        ax.axhline(res["eol_threshold"], color=config.EOL_COLOR, ls="--", lw=1.4,
                   label=f"EOL = {res['eol_threshold']:.3f} Ah")
    if res["eol_cycle"] is not None:
        idx = int(np.argmin(np.abs(res["cycles"] - res["eol_cycle"])))
        ax.plot(res["cycles"][idx], res["capacities"][idx], marker="X", color=config.EOL_COLOR,
                markersize=9, ls="none")
        ax.annotate(f"EOL@{res['eol_cycle']:.0f}", (res["cycles"][idx], res["capacities"][idx]),
                    textcoords="offset points", xytext=(5, -14), color=config.EOL_COLOR,
                    fontsize=config.ANNOTATION_SIZE - 1)

    # Knee marker
    if res["knee_cycle"] is not None:
        ax.axvline(res["knee_cycle"], color=config.KNEE_COLOR, ls=":", lw=1.3, alpha=0.9)
        ax.plot(res["knee_cycle"], res["knee_capacity"], marker="^", color=config.KNEE_COLOR,
                markersize=9)
        ax.annotate(f"Knee: {res['knee_cycle']:.0f}, {res['knee_capacity']:.3f} Ah",
                    (res["knee_cycle"], res["knee_capacity"]),
                    textcoords="offset points", xytext=(5, 8), color=config.KNEE_COLOR,
                    fontsize=config.ANNOTATION_SIZE - 1)

    ax.legend(frameon=False, fontsize=config.LEGEND_SIZE - 1, loc="best")


def plot_capacity_degradation(df: pd.DataFrame, dataset_name: str, save: bool = True) -> list[dict]:
    """Plot per-cell capacity degradation with EOL + knee, save figures + CSV."""
    setup_style()

    if "cell_id" not in df.columns:
        print(f"[degradation] {dataset_name}: no cell_id column (skip).")
        return []

    cells = sorted(df["cell_id"].dropna().unique().tolist())
    results: list[dict] = []
    cell_data: list[tuple] = []

    for cell in cells:
        sub = utils.first_cycle_of_cell(df, cell)
        if sub.empty:
            continue
        res = analyze_cell(sub["cycle"].to_numpy(), sub["capacity"].to_numpy())
        res["cell_id"] = cell
        results.append(res)
        cell_data.append((cell, res))

    # Individual per-cell plots.
    fig_dir = config.dataset_fig_dir(dataset_name)
    for cell, res in cell_data:
        fig, ax = plt.subplots(figsize=config.FIGURE_SINGLE)
        _plot_one_cell(ax, cell, res)
        fig.suptitle(f"{dataset_name} - Capacity Degradation - Cell {cell}", y=1.02)
        if save:
            out = fig_dir / f"capacity_degradation_{cell}.png"
            fig.savefig(out, bbox_inches="tight", dpi=config.DPI)
        plt.close(fig)

    # Combined plot: facet if <= 12 cells, else overlay.
    n_cells = len(cell_data)
    if n_cells:
        if n_cells <= 12:
            ncols = min(3, n_cells)
            nrows = int(np.ceil(n_cells / ncols))
            fig, axes = plt.subplots(nrows, ncols,
                                     figsize=(4 * ncols, 3.5 * nrows), squeeze=False)
            for ax_row in axes:
                for ax in ax_row:
                    ax.axis("off")
            for k, (cell, res) in enumerate(cell_data):
                r, c = divmod(k, ncols)
                ax = axes[r][c]
                ax.axis("on")
                _plot_one_cell(ax, cell, res)
            fig.suptitle(f"{dataset_name} - Capacity Degradation (all cells)", y=1.0)
            fig.tight_layout()
        else:
            fig, ax = plt.subplots(figsize=config.FIGURE_SINGLE)
            cmap = plt.cm.get_cmap("tab20", n_cells)
            for k, (cell, res) in enumerate(cell_data):
                ax.plot(res["cycles"], res["capacities"], "o-", markersize=3, lw=1,
                        color=cmap(k), label=f"{cell}")
            ax.set_xlabel("Cycle")
            ax.set_ylabel("Capacity (Ah)")
            ax.set_title(f"{dataset_name} - Capacity Degradation (all cells)")
            ax.legend(frameon=False, fontsize=8, ncol=2)
        if save:
            out = fig_dir / "capacity_degradation_all_cells.png"
            fig.savefig(out, bbox_inches="tight", dpi=config.DPI)
            print(f"Saved {out}")
        plt.close(fig)

    # CSV of knee-point analysis.
    csv_rows = []
    for res in results:
        csv_rows.append({
            "cell_id": res["cell_id"],
            "n_points": res["n_points"],
            "nominal_capacity_Ah": res["nominal_capacity"],
            "eol_threshold_Ah": res["eol_threshold"],
            "eol_cycle": res["eol_cycle"],
            "eol_reached": res["eol_reached"],
            "last_capacity_Ah": res["last_capacity"],
            "soh_last": res["soh_last"],
            "knee_detected": res["knee_detected"],
            "method": res["method"],
            "bacon_watts_cycle": res["bacon_watts_cycle"],
            "bacon_watts_capacity_Ah": res["bacon_watts_capacity"],
            "max_curvature_cycle": res["max_curvature_cycle"],
            "max_curvature_capacity_Ah": res["max_curvature_capacity"],
            "agreement": res["agreement"],
            "knee_cycle": res["knee_cycle"],
            "knee_capacity_Ah": res["knee_capacity"],
            "slope_before_Ah_per_cycle": res["slope_before"],
            "slope_after_Ah_per_cycle": res["slope_after"],
            "degradation_type": res["degradation_type"],
            "knee_to_eol_gap_cycles": res["knee_to_eol_gap"],
        })
    csv_df = pd.DataFrame(csv_rows)
    if save and not csv_df.empty:
        out = fig_dir / "knee_point_analysis.csv"
        csv_df.to_csv(out, index=False)
        print(f"Saved {out}")

    # Console report.
    for res in results:
        _print_cell_report(dataset_name, res)

    return results


def _print_cell_report(dataset_name: str, res: dict) -> None:
    print(f"\nDataset: {dataset_name}")
    print(f"Cell: {res['cell_id']}")
    print(f"Nominal capacity: {res['nominal_capacity']:.3f} Ah")
    print(f"EOL threshold (80%): {res['eol_threshold']:.3f} Ah")
    print(f"EOL cycle: {res['eol_cycle'] if res['eol_cycle'] is not None else 'not reached'}")
    print(f"Capacity at last cycle: {res['last_capacity']:.3f} Ah")
    print(f"SOH at last cycle: {res['soh_last']*100:.1f}%" if np.isfinite(res['soh_last']) else "SOH at last cycle: N/A")
    if not res["enough_data"]:
        print(f"Knee point detected: No (insufficient data, < {kpd.MIN_POINTS} cycles)")
    else:
        print(f"Knee point detected: {'Yes' if res['knee_detected'] else 'No'}")
    print(f"Method A (Bacon-Watts): cycle={res['bacon_watts_cycle']}, capacity={res['bacon_watts_capacity']}")
    print(f"Method B (Max curvature): cycle={res['max_curvature_cycle']}, capacity={res['max_curvature_capacity']}")
    print(f"Agreement: {res['agreement']}")
    print(f"Degradation type: {res['degradation_type']}")
    print(f"Degradation rate before knee: {res['slope_before']:.5f} Ah/cycle" if np.isfinite(res['slope_before']) else "Degradation rate before knee: N/A")
    print(f"Degradation rate after knee: {res['slope_after']:.5f} Ah/cycle" if np.isfinite(res['slope_after']) else "Degradation rate after knee: N/A")
    print(f"Knee-to-EOL gap: {res['knee_to_eol_gap']} cycles" if np.isfinite(res['knee_to_eol_gap']) else "Knee-to-EOL gap: N/A")
