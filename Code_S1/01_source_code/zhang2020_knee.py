"""Knee-point (KP) detection for the Zhang 2020 lithium-ion battery dataset.

Reads ``Capacity data.zip`` and ``EIS data.zip`` directly (no manual
extraction), builds the SOH-vs-cycle degradation curve for every cell, and
detects the knee point with the curvature method

    kappa = |y''| / (1 + y'^2)^(3/2)

plus an independent Bacon-Watts two-segment linear-fit change-point as a
comparison.  EOL is defined at SOH = 0.80.

Usage
-----
.. code-block:: powershell

    python zhang2020_knee.py --data-root "raw_datasets\\Zhang2020" --output-dir "./results/zhang2020"
"""

from __future__ import annotations

import argparse
import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline
from scipy.signal import find_peaks

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

from eda_visualization.knee_point_detection import detect_knee_point_bacon_watts

import zhang2020_knee_config as cfg


# --------------------------------------------------------------------------- #
# ZIP helpers
# --------------------------------------------------------------------------- #
def find_zip(data_root: Path, name: str) -> Path:
    p = data_root / name
    if not p.is_file():
        raise FileNotFoundError(f"ZIP not found: {p}")
    return p


def _capacity_members(zf: zipfile.ZipFile) -> list[str]:
    return [
        n for n in zf.namelist()
        if n.endswith(".txt") and "Data_Capacity" in n
        and "__MACOSX" not in n and "/._" not in n
    ]


def _eis_members(zf: zipfile.ZipFile) -> list[str]:
    return [
        n for n in zf.namelist()
        if n.endswith(".txt") and "EIS_state" in n
        and "__MACOSX" not in n and "/._" not in n
    ]


# --------------------------------------------------------------------------- #
# Capacity parsing
# --------------------------------------------------------------------------- #
def parse_capacity_file(zf: zipfile.ZipFile, name: str) -> pd.DataFrame:
    """Return per-cycle discharge capacity for one cell file.

    The raw file is a per-sample charge/discharge time series.  The discharge
    capacity of a cycle is the maximum cumulative capacity reached in the
    ``ox/red == 0`` (reduction / discharge) half-cycle.
    """
    m = re.search(r"Data_Capacity_(\d+)C(\d+)\.txt", name)
    temp = int(m.group(1))
    cell = f"{temp}C{int(m.group(2)):02d}"

    raw = zf.read(name).decode("latin-1")
    df = pd.read_csv(io.StringIO(raw), sep="\t", skiprows=1, header=None, engine="python")
    ncol = df.shape[1]
    # 4-column format: time/s, cycle number, ox/red, Capacity/mA.h
    # 6-column format: time/s, cycle number, ox/red, Ewe/V, I/mA, Capacity/mA.h
    col_cycle, col_ox, col_cap = 1, 2, (3 if ncol == 4 else 5)
    df = df.iloc[:, [col_cycle, col_ox, col_cap]]
    df.columns = ["cycle_number", "ox_red", "capacity_mAh"]
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["cycle_number", "ox_red", "capacity_mAh"])

    discharge = df[df["ox_red"] == cfg.DISCHARGE_OX_RED]
    per_cycle = discharge.groupby("cycle_number")["capacity_mAh"].max()
    per_cycle = per_cycle.reset_index()
    per_cycle.columns = ["cycle_number", "discharge_capacity_mAh"]
    per_cycle["cell_id"] = cell
    per_cycle["aging_temperature"] = temp
    per_cycle["cycle_number"] = per_cycle["cycle_number"].astype(int)
    return per_cycle[["cell_id", "aging_temperature", "cycle_number", "discharge_capacity_mAh"]]


def parse_all_capacity(data_root: Path) -> pd.DataFrame:
    zf = zipfile.ZipFile(find_zip(data_root, cfg.CAPACITY_ZIP_NAME))
    frames = [parse_capacity_file(zf, n) for n in _capacity_members(zf)]
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["cell_id", "cycle_number"]).reset_index(drop=True)
    return df


def build_soh_curves(capacity_long: pd.DataFrame) -> dict[str, dict]:
    """Return one SOH-vs-cycle curve per cell.

    ``SOH = Q_discharge(n) / Q_ref`` with ``Q_ref = Q_discharge(cycle 0)``.
    """
    curves: dict[str, dict] = {}
    for cell, sub in capacity_long.groupby("cell_id"):
        sub = sub.sort_values("cycle_number")
        cycles = sub["cycle_number"].to_numpy(dtype=float)
        caps = sub["discharge_capacity_mAh"].to_numpy(dtype=float)
        ref = caps[cycles == cfg.SOH_REFERENCE_CYCLE]
        if ref.size == 0:
            ref_val = float(np.max(caps))
        else:
            ref_val = float(ref[0])
        soh = caps / ref_val if ref_val > 0 else np.full_like(caps, np.nan)
        temp = float(sub["aging_temperature"].iloc[0])
        curves[cell] = {"cycles": cycles, "soh": soh, "capacity_mAh": caps,
                        "temperature": temp, "ref_capacity_mAh": ref_val}
    return curves


# --------------------------------------------------------------------------- #
# Curvature helpers
# --------------------------------------------------------------------------- #
def _normalize_x(x: np.ndarray) -> np.ndarray:
    return (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else np.zeros_like(x)


def _estimate_sigma(soh: np.ndarray) -> float:
    """Robust noise estimate (MAD of cycle-to-cycle SOH differences)."""
    d = np.diff(soh)
    if d.size == 0:
        return 0.0
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2))


def _noise_s_frac(soh: np.ndarray) -> float:
    """Noise-optimal smoothing fraction of TSS.

    ``s = (n - sqrt(2n)) * sigma^2`` for a smoothing spline with known noise
    level sigma (Reinsch smoothing-spline convention).
    """
    n = len(soh)
    tss = float(np.sum((soh - soh.mean()) ** 2))
    if tss <= 0:
        return 0.0
    sigma = _estimate_sigma(soh)
    s0 = max(n - np.sqrt(2 * n), 0.0) * sigma ** 2
    return float(s0 / tss)


def _fit_spline(x: np.ndarray, y: np.ndarray, s_frac: float) -> UnivariateSpline:
    tss = float(np.sum((y - y.mean()) ** 2))
    s = s_frac * tss if tss > 0 else 0.0
    return UnivariateSpline(x, y, k=cfg.SPLINE_K, s=s)


def _curvature_profile(x: np.ndarray, y: np.ndarray, s_frac: float):
    spl = _fit_spline(x, y, s_frac)
    xg = np.linspace(0.0, 1.0, cfg.GRID_POINTS)
    yg = spl(xg)
    d1 = spl.derivative(1)(xg)
    d2 = spl.derivative(2)(xg)
    denom = np.power(1.0 + d1 ** 2, 1.5)
    curv = np.abs(d2) / np.where(denom == 0, np.inf, denom)
    return xg, yg, curv, d2


def _accel_ratio(soh: np.ndarray, s_frac: float) -> float:
    """Ratio of late-life vs early/mid-life smoothed fade slope (acceleration).

    > 1 means the fade accelerates late in life (a knee); ~1 means linear;
    < 1 means early-fade-dominated / decelerating.
    """
    x = _normalize_x(np.arange(len(soh), dtype=float))
    spl = _fit_spline(x, soh, s_frac)
    xg = np.linspace(0.0, 1.0, cfg.GRID_POINTS)
    d1 = spl.derivative(1)(xg)
    early = np.mean(d1[(xg >= 0.15) & (xg <= 0.35)])
    late = np.mean(d1[(xg >= 0.65) & (xg <= 0.85)])
    if early == 0:
        return np.nan
    return float(abs(late / early))


def _knee_candidate(cycles: np.ndarray, soh: np.ndarray, s_frac: float) -> dict | None:
    """Max-curvature candidate (interior, accelerating) for one smoothing setting."""
    x = _normalize_x(cycles)
    xg, yg, curv, d2 = _curvature_profile(x, soh, s_frac)

    lo_i = int(cfg.EARLY_FADE_FRACTION * cfg.GRID_POINTS)
    hi_i = int((1.0 - cfg.EDGE_FRACTION) * cfg.GRID_POINTS)
    peaks, _ = find_peaks(curv)
    interior = [p for p in peaks if lo_i <= p <= hi_i]
    accelerating = [p for p in interior if d2[p] < 0.0]
    if not accelerating:
        return None
    accelerating = sorted(accelerating, key=lambda p: curv[p], reverse=True)
    best = accelerating[0]
    cycle = float(cycles.min() + xg[best] * (cycles.max() - cycles.min()))
    return {
        "cycle": cycle,
        "soh": float(yg[best]),
        "curvature": float(curv[best]),
        "d2": float(d2[best]),
        "n_peaks": len(accelerating),
        "second_peak_ratio": float(curv[accelerating[1]] / curv[best]) if len(accelerating) > 1 else 0.0,
    }


def _sensitivity_sweep(cycles: np.ndarray, soh: np.ndarray, s0_frac: float) -> dict:
    positions = []
    for m in cfg.SMOOTH_SWEEP_MULTS:
        try:
            cand = _knee_candidate(cycles, soh, m * s0_frac)
        except Exception:
            cand = None
        if cand is not None:
            positions.append(cand["cycle"])
    if positions:
        spread = float(np.max(positions) - np.min(positions))
    else:
        spread = np.nan
    return {
        "positions": positions,
        "spread": spread,
        "detect_frac": len(positions) / len(cfg.SMOOTH_SWEEP_MULTS),
    }


def _confidence(sweep: dict, cycle_range: float, method_agreement: str) -> str:
    df = sweep["detect_frac"]
    spread = sweep["spread"]
    tol = cfg.STABLE_TOL_FRACTION * cycle_range
    if df < cfg.DETECT_FRAC_MIN:
        return "UNRELIABLE"
    stable = np.isfinite(spread) and spread <= tol
    if stable:
        return "HIGH" if df >= 0.8 else "MEDIUM"
    # Location unstable across smoothing, but agreement with the independent
    # Bacon-Watts method still supports the knee (MEDIUM rather than LOW).
    if method_agreement == "AGREE":
        return "MEDIUM"
    return "LOW"


# --------------------------------------------------------------------------- #
# EOL
# --------------------------------------------------------------------------- #
def _compute_eol(cycles: np.ndarray, soh: np.ndarray) -> dict:
    below = np.where(soh < cfg.EOL_SOH)[0]
    if below.size == 0:
        return {"eol_cycle": np.nan, "eol_soh": cfg.EOL_SOH, "eol_status": "EOL_NOT_OBSERVED", "reached": False}
    j = int(below[0])
    if j == 0:
        eol_cycle = float(cycles[0])
    else:
        x0, x1 = cycles[j - 1], cycles[j]
        y0, y1 = soh[j - 1], soh[j]
        eol_cycle = float(x0 + (cfg.EOL_SOH - y0) * (x1 - x0) / (y1 - y0)) if y0 != y1 else float(x1)
    return {"eol_cycle": eol_cycle, "eol_soh": cfg.EOL_SOH, "eol_status": "EOL_OBSERVED", "reached": True}


# --------------------------------------------------------------------------- #
# Main detection per cell
# --------------------------------------------------------------------------- #
def detect_knee(cell: str, cycles: np.ndarray, soh: np.ndarray) -> dict:
    cycles = np.asarray(cycles, dtype=float)
    soh = np.asarray(soh, dtype=float)
    mask = np.isfinite(cycles) & np.isfinite(soh)
    cycles, soh = cycles[mask], soh[mask]
    order = np.argsort(cycles)
    cycles, soh = cycles[order], soh[order]
    n = len(cycles)
    cycle_range = float(cycles.max() - cycles.min()) if n > 1 else np.nan

    result = {
        "cell_id": cell,
        "n_observations": n,
        "max_cycle": float(cycles.max()) if n else np.nan,
        "min_soh": float(soh.min()) if n else np.nan,
        "total_soh_drop": float(soh[0] - soh[-1]) if n else np.nan,
        "knee_cycle": np.nan,
        "knee_soh": np.nan,
        "knee_curvature": np.nan,
        "knee_status": "INSUFFICIENT_DATA",
        "knee_reliability": "UNRELIABLE",
        "knee_cycle_comparison": np.nan,
        "method_agreement": "N/A",
        "bw_knee_cycle": np.nan,
        "sweep_spread_cycles": np.nan,
        "sweep_detect_frac": 0.0,
        "accel_ratio": np.nan,
        "detection_method": "max_curvature",
        "notes": "",
    }

    if n < cfg.MIN_POINTS:
        result["notes"] = f"insufficient data ({n} observations < {cfg.MIN_POINTS})"
        return result

    s0_frac = _noise_s_frac(soh)
    primary_s_frac = cfg.SMOOTH_PRIMARY_MULT * s0_frac

    # Bacon-Watts comparison (always computed).
    bw = detect_knee_point_bacon_watts(cycles, soh)
    if bw.get("converged"):
        result["bw_knee_cycle"] = bw["knee_cycle"]
        result["knee_cycle_comparison"] = bw["knee_cycle"]

    # Acceleration gate: a genuine knee requires sustained late-life acceleration.
    accel_ratio = _accel_ratio(soh, primary_s_frac)
    result["accel_ratio"] = accel_ratio

    total_drop = result["total_soh_drop"]
    drop_ok = (not np.isnan(total_drop)) and total_drop >= cfg.MIN_SOH_DROP
    accel_ok = (not np.isnan(accel_ratio)) and accel_ratio >= cfg.ACCEL_RATIO_THRESHOLD

    if not (drop_ok and accel_ok):
        result["knee_status"] = "NO_KNEE_DETECTED"
        result["knee_reliability"] = "UNRELIABLE"
        if not drop_ok:
            result["notes"] = f"degradation too small (drop={total_drop:.3f} < {cfg.MIN_SOH_DROP})"
        else:
            result["notes"] = (
                f"no sustained late-life acceleration (accel_ratio={accel_ratio:.2f} < "
                f"{cfg.ACCEL_RATIO_THRESHOLD}; linear or early-fade-dominated)"
            )
        return result

    primary = _knee_candidate(cycles, soh, primary_s_frac)

    if primary is None:
        result["knee_status"] = "NO_KNEE_DETECTED"
        result["knee_reliability"] = "UNRELIABLE"
        result["notes"] = "no interior accelerating curvature peak"
        sweep = _sensitivity_sweep(cycles, soh, s0_frac)
        result["sweep_spread_cycles"] = sweep["spread"]
        result["sweep_detect_frac"] = sweep["detect_frac"]
        return result

    result["knee_cycle"] = primary["cycle"]
    result["knee_soh"] = primary["soh"]
    result["knee_curvature"] = primary["curvature"]

    sweep = _sensitivity_sweep(cycles, soh, s0_frac)
    result["sweep_spread_cycles"] = sweep["spread"]
    result["sweep_detect_frac"] = sweep["detect_frac"]

    # Method agreement vs Bacon-Watts (computed before confidence).
    if result["bw_knee_cycle"] is not None and np.isfinite(result["bw_knee_cycle"]):
        tol = cfg.BW_AGREEMENT_TOL_FRACTION * cycle_range
        if abs(primary["cycle"] - result["bw_knee_cycle"]) <= tol:
            result["method_agreement"] = "AGREE"
        else:
            result["method_agreement"] = "DISAGREE"
    else:
        result["method_agreement"] = "N/A"

    result["knee_reliability"] = _confidence(sweep, cycle_range, result["method_agreement"])
    if result["knee_reliability"] == "UNRELIABLE":
        result["knee_status"] = "NO_KNEE_DETECTED"
        result["knee_cycle"] = np.nan
        result["knee_soh"] = np.nan
        result["knee_curvature"] = np.nan
        result["notes"] = "curvature peak not robust to smoothing"
        return result

    if result["method_agreement"] == "DISAGREE":
        result["knee_status"] = "AMBIGUOUS_KNEE"
    elif primary["second_peak_ratio"] >= cfg.AMBIGUITY_RATIO:
        result["knee_status"] = "AMBIGUOUS_KNEE"
    else:
        result["knee_status"] = "KNEE_DETECTED"

    result["notes"] = (
        f"max-curvature knee; sweep spread={sweep['spread']:.1f} cyc "
        f"(detect {sweep['detect_frac']:.2f}), accel_ratio={accel_ratio:.2f}, BW={result['bw_knee_cycle']}"
    )
    return result


# --------------------------------------------------------------------------- #
# Reporting / CSV
# --------------------------------------------------------------------------- #
def _build_knee_points_row(res: dict, temperature: float) -> dict:
    eol = _compute_eol(res["cycles"], res["soh"])
    knee_cycle = res["knee_cycle"]
    if np.isfinite(knee_cycle) and eol["reached"]:
        gap = eol["eol_cycle"] - knee_cycle
        if abs(gap) <= 0.05 * res["max_cycle"]:
            relation = "KP_NEAR_EOL"
        elif gap > 0:
            relation = "KP_BEFORE_EOL"
        else:
            relation = "KP_AFTER_EOL"
    else:
        relation = "RELATION_UNKNOWN"

    return {
        "dataset": cfg.DATASET_NAME,
        "cell_id": res["cell_id"],
        "aging_temperature": temperature,
        "n_capacity_observations": res["n_observations"],
        "max_cycle": res["max_cycle"],
        "min_soh": res["min_soh"],
        "knee_cycle": knee_cycle if np.isfinite(knee_cycle) else np.nan,
        "knee_soh": res["knee_soh"] if np.isfinite(res["knee_soh"]) else np.nan,
        "knee_curvature": res["knee_curvature"] if np.isfinite(res["knee_curvature"]) else np.nan,
        "knee_status": res["knee_status"],
        "knee_reliability": res["knee_reliability"],
        "knee_cycle_comparison": res["knee_cycle_comparison"],
        "method_agreement": res["method_agreement"],
        "eol_cycle": eol["eol_cycle"] if np.isfinite(eol["eol_cycle"]) else np.nan,
        "eol_soh": cfg.EOL_SOH,
        "eol_status": eol["eol_status"],
        "knee_eol_relation": relation,
        "detection_method": res["detection_method"],
        "notes": res["notes"],
    }


# --------------------------------------------------------------------------- #
# EIS parsing + knee association
# --------------------------------------------------------------------------- #
def parse_eis_and_associate(data_root: Path, results: list[dict]) -> pd.DataFrame:
    zf = zipfile.ZipFile(find_zip(data_root, cfg.EIS_ZIP_NAME))
    knee_map = {}
    for r in results:
        if np.isfinite(r["knee_cycle"]):
            knee_map[r["cell_id"]] = r["knee_cycle"]

    rows = []
    for name in _eis_members(zf):
        m = re.search(r"EIS_state_([IVX]+)_(\d+C\d+)\.txt", name)
        if not m:
            continue
        state = m.group(1)
        cell = m.group(2)
        temp = int(cell[: cell.index("C")])
        cell_fmt = f"{temp}C{int(cell[cell.index('C') + 1:]):02d}"
        raw = zf.read(name).decode("latin-1")
        df = pd.read_csv(io.StringIO(raw), sep="\t", header=None, engine="python")
        first = str(df.iloc[0, 0]).strip()
        if not re.match(r"^[-+]?\d", first):  # header row present
            df = df.iloc[1:].reset_index(drop=True)
        df = df.iloc[:, [1, 2]]
        df.columns = ["eis_cycle", "freq_Hz"]
        df = df.apply(pd.to_numeric, errors="coerce")
        # one row per EIS spectrum (cycle): use the first frequency point
        cycles = df.groupby("eis_cycle")["freq_Hz"].first().reset_index()
        for eis_cycle in cycles["eis_cycle"].astype(int):
            cap_cycle = eis_cycle - 1  # EIS is 1-indexed, capacity 0-indexed
            knee = knee_map.get(cell_fmt)
            if knee is not None and np.isfinite(knee):
                cyc_to_knee = knee - cap_cycle
                stage = "PRE_KNEE" if cap_cycle < knee else "POST_KNEE"
            else:
                cyc_to_knee = np.nan
                stage = "UNKNOWN"
            rows.append({
                "cell_id": cell_fmt,
                "measurement_state": state,
                "eis_cycle": eis_cycle,
                "capacity_cycle": cap_cycle,
                "knee_cycle": knee,
                "cycles_to_knee": cyc_to_knee,
                "degradation_stage": stage,
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_cell(cell: str, res: dict, fig_dir: Path) -> None:
    cycles = res["cycles"]
    soh = res["soh"]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(cycles, soh, ".", color="#0173B2", ms=4, alpha=0.7, label="Observed SOH")

    if res["n_observations"] >= cfg.MIN_POINTS:
        x = _normalize_x(cycles)
        spl = _fit_spline(x, soh, cfg.SMOOTH_PRIMARY_MULT * _noise_s_frac(soh))
        xg = np.linspace(0, 1, cfg.GRID_POINTS)
        ax.plot(cycles.min() + xg * (cycles.max() - cycles.min()), spl(xg),
                "-", color="#0173B2", lw=1.6, alpha=0.85, label="Smoothed SOH")

    ax.axhline(cfg.EOL_SOH, color="#D62728", ls="--", lw=1.4, label="EOL = 80%")

    eol = _compute_eol(cycles, soh)
    if eol["reached"]:
        ax.plot(eol["eol_cycle"], cfg.EOL_SOH, marker="X", color="#D62728", ms=9, ls="none")
        ax.annotate(f"EOL @ {eol['eol_cycle']:.0f}", (eol["eol_cycle"], cfg.EOL_SOH),
                    textcoords="offset points", xytext=(5, -14), color="#D62728", fontsize=9)

    if np.isfinite(res["knee_cycle"]):
        ax.plot(res["knee_cycle"], res["knee_soh"], marker="^", color="#2CA02C", ms=11)
        ax.annotate(f"KP = {res['knee_cycle']:.0f}\nSOH = {res['knee_soh']*100:.1f}%",
                    (res["knee_cycle"], res["knee_soh"]),
                    textcoords="offset points", xytext=(6, 10), color="#2CA02C", fontsize=9)
    if res["bw_knee_cycle"] is not None and np.isfinite(res["bw_knee_cycle"]):
        bw_soh = np.interp(res["bw_knee_cycle"], cycles, soh)
        ax.plot(res["bw_knee_cycle"], bw_soh, marker="s", color="#9467BD", ms=8)
        ax.annotate(f"BW = {res['bw_knee_cycle']:.0f}", (res["bw_knee_cycle"], bw_soh),
                    textcoords="offset points", xytext=(6, -14), color="#9467BD", fontsize=9)

    if not np.isfinite(res["knee_cycle"]):
        ax.text(0.5, 0.5, "No reliable knee detected", transform=ax.transAxes,
                ha="center", va="center", fontsize=12, color="#888888")

    ax.set_title(f"{cell} ({res['temperature']:.0f}°C) — {res['knee_status']} ({res['knee_reliability']})")
    ax.set_xlabel("Cycle number")
    ax.set_ylabel("SOH (fraction)")
    ax.legend(frameon=False, fontsize=8, loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / f"{cell}_knee.png", dpi=cfg.FIGURE_DPI)
    plt.close(fig)


def plot_cell_publication(
    cell: str,
    res: dict,
    fig_dir: Path,
    focus_xlim: tuple = (0.0, 220.0),
    focus_ylim: tuple = (0.35, 1.02),
) -> None:
    """Publication-quality knee-point figures for one cell (focus + full view).

    Produces ``{cell}_knee_focus.png`` (zoomed into the knee region) and
    ``{cell}_knee_full.png`` (full observed cycle range) from the same raw SOH
    curve.  The knee / Bacon-Watts / EOL annotations are read from ``res`` (the
    already-computed values, e.g. loaded from ``knee_points.csv``), so no knee
    point is re-detected here.
    """
    cycles = np.asarray(res["cycles"], dtype=float)
    soh = np.asarray(res["soh"], dtype=float)
    temp = res.get("temperature", np.nan)
    eol = _compute_eol(cycles, soh)

    knee_cycle = res.get("knee_cycle", np.nan)
    knee_soh = res.get("knee_soh", np.nan)
    bw_cycle = res.get("bw_knee_cycle", np.nan)
    if bw_cycle is None:
        bw_cycle = np.nan

    x = _normalize_x(cycles)
    spl = _fit_spline(x, soh, cfg.SMOOTH_PRIMARY_MULT * _noise_s_frac(soh))
    xg = np.linspace(0.0, 1.0, cfg.GRID_POINTS)
    smooth_x = cycles.min() + xg * (cycles.max() - cycles.min())
    smooth_y = spl(xg)

    max_cycle = float(cycles.max())

    def _draw(ax, subtitle: str) -> None:
        ax.plot(cycles, soh, "o", color="#1f77b4", ms=4, mec="white", mew=0.3,
                alpha=0.8, label="Observed SOH", zorder=3)
        ax.plot(smooth_x, smooth_y, "-", color="#1f77b4", lw=1.6,
                label="Smoothed SOH", zorder=2)

        # EOL reference line + marker.
        ax.axhline(cfg.EOL_SOH, color="#d62728", ls="--", lw=1.3, zorder=1)
        if eol["reached"] and np.isfinite(eol["eol_cycle"]):
            ax.plot(eol["eol_cycle"], cfg.EOL_SOH, marker="X", color="#d62728",
                    ms=9, ls="none", mew=1.6, zorder=5)
            ax.annotate(
                f"EOL = {eol['eol_cycle']:.0f} cycles\nSOH = {cfg.EOL_SOH*100:.0f}%",
                (eol["eol_cycle"], cfg.EOL_SOH),
                textcoords="offset points", xytext=(-12, -20),
                color="#d62728", fontsize=9, ha="right",
            )

        # Bacon-Watts change point.
        if np.isfinite(bw_cycle):
            bw_soh = float(np.interp(bw_cycle, cycles, soh))
            ax.plot(bw_cycle, bw_soh, marker="s", color="#9467bd", ms=8,
                    ls="none", mew=1.4, zorder=5)
            ax.annotate(
                f"BW = {bw_cycle:.0f} cycles",
                (bw_cycle, bw_soh),
                textcoords="offset points", xytext=(8, -16),
                color="#9467bd", fontsize=9, ha="left",
            )

        # Curvature knee point.
        if np.isfinite(knee_cycle) and np.isfinite(knee_soh):
            ax.plot(knee_cycle, knee_soh, marker="^", color="#2ca02c", ms=11,
                    ls="none", mew=1.4, zorder=5)
            ax.annotate(
                f"KP = {knee_cycle:.0f} cycles\nSOH = {knee_soh*100:.1f}%",
                (knee_cycle, knee_soh),
                textcoords="offset points", xytext=(8, 12),
                color="#2ca02c", fontsize=9, ha="left",
            )

        ax.set_xlabel("Cycle number")
        ax.set_ylabel("State of health (SOH)")
        ax.legend(frameon=True, fontsize=9, loc="upper right", framealpha=0.9,
                  edgecolor="#cccccc")
        ax.grid(color="#d9d9d9", linestyle="--", linewidth=0.6, alpha=0.7)
        ax.set_axisbelow(True)
        ax.text(0.98, 0.03, subtitle, transform=ax.transAxes, ha="right",
                va="bottom", fontsize=9, color="#555555")

    # --- Focus view (knee region) ------------------------------------- #
    fig, ax = plt.subplots(figsize=(7, 5))
    _draw(ax, "Detailed view: cycles 0–220")
    ax.set_title(f"{cell} ({temp:.0f}°C) — Knee Point Detection")
    ax.set_xlim(*focus_xlim)
    ax.set_ylim(*focus_ylim)
    fig.tight_layout()
    fig.savefig(fig_dir / f"{cell}_knee_focus.png", dpi=cfg.FIGURE_DPI)
    plt.close(fig)

    # --- Full view (complete observed range) -------------------------- #
    fig, ax = plt.subplots(figsize=(7, 5))
    _draw(ax, f"Full degradation curve: cycles 0–{max_cycle:.0f}")
    ax.set_title(f"{cell} ({temp:.0f}°C) — Full Degradation Curve")
    ax.set_xlim(0, max_cycle)
    ax.set_ylim(0.0, 1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / f"{cell}_knee_full.png", dpi=cfg.FIGURE_DPI)
    plt.close(fig)


def plot_all_degradation(curves: dict, fig_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 6))
    cmap = plt.colormaps["tab20"].resampled(len(curves))
    for k, cell in enumerate(sorted(curves, key=lambda c: (int(c[:2]), int(c[3:])))):
        r = curves[cell]
        ax.plot(r["cycles"], r["soh"], lw=1, color=cmap(k), label=f"{cell} ({r['temperature']:.0f}°C)")
    ax.axhline(cfg.EOL_SOH, color="#D62728", ls="--", lw=1.4, label="EOL = 80%")
    ax.set_xlabel("Cycle number")
    ax.set_ylabel("SOH (fraction)")
    ax.set_title(f"{cfg.DATASET_NAME} — SOH degradation curves (all cells)")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="center left", bbox_to_anchor=(1, 0.5))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / cfg.ALL_DEGRADATION_FIGURE, dpi=cfg.FIGURE_DPI)
    plt.close(fig)


def plot_knee_summary(results: list[dict], fig_dir: Path) -> None:
    det = [r for r in results if np.isfinite(r["knee_cycle"])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    if det:
        cells = [r["cell_id"] for r in det]
        days = [r["knee_cycle"] for r in det]
        order = np.argsort(days)
        cells = [cells[i] for i in order]
        days = [days[i] for i in order]
        axes[0].barh(cells, days, color="#2CA02C")
        axes[0].set_xlabel("Knee cycle")
        axes[0].set_title("Detected knee points (by cell)")
        axes[0].grid(axis="x", alpha=0.3)
        sohs = [r["knee_soh"] for r in det]
        axes[1].scatter(days, sohs, color="#9467BD", zorder=3)
        for c, d, s in zip(cells, days, sohs):
            axes[1].annotate(c, (d, s), textcoords="offset points", xytext=(4, 4), fontsize=8)
        axes[1].axhline(cfg.EOL_SOH, color="#D62728", ls="--", lw=1.2, label="EOL = 80%")
        axes[1].set_xlabel("Knee cycle")
        axes[1].set_ylabel("Knee SOH (fraction)")
        axes[1].set_title("Knee cycle vs knee SOH")
        axes[1].legend(frameon=False, fontsize=8)
        axes[1].grid(alpha=0.3)
    else:
        axes[0].text(0.5, 0.5, "No reliable knee detected", transform=axes[0].transAxes,
                     ha="center", va="center", fontsize=12, color="#888888")
        axes[0].set_axis_off()
        axes[1].set_axis_off()
    fig.suptitle(f"{cfg.DATASET_NAME} — Knee-point summary ({len(det)} cells with a knee)")
    fig.tight_layout()
    fig.savefig(fig_dir / cfg.ALL_KNEE_SUMMARY_FIGURE, dpi=cfg.FIGURE_DPI)
    plt.close(fig)


def plot_curvature(results: list[dict], fig_dir: Path) -> None:
    n = len(results)
    ncols = 4
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for k, r in enumerate(sorted(results, key=lambda x: (int(x["cell_id"][:2]), int(x["cell_id"][3:])))):
        ax = axes[k // ncols][k % ncols]
        ax.axis("on")
        if r["n_observations"] >= cfg.MIN_POINTS:
            x = _normalize_x(r["cycles"])
            xg, yg, curv, _ = _curvature_profile(x, r["soh"], cfg.SMOOTH_PRIMARY_MULT * _noise_s_frac(r["soh"]))
            real_x = r["cycles"].min() + xg * (r["cycles"].max() - r["cycles"].min())
            ax.plot(real_x, curv, lw=1.2, color="#0173B2")
            if np.isfinite(r["knee_cycle"]):
                ax.axvline(r["knee_cycle"], color="#2CA02C", ls=":", lw=1.2)
        ax.set_title(r["cell_id"], fontsize=10)
        ax.tick_params(labelsize=8)
    fig.suptitle(f"{cfg.DATASET_NAME} — curvature vs cycle (green = knee)")
    fig.tight_layout()
    fig.savefig(fig_dir / cfg.CURVATURE_FIGURE, dpi=cfg.FIGURE_DPI)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Zhang2020 knee-point detection")
    p.add_argument("--data-root", required=True, help="folder containing the two ZIPs")
    p.add_argument("--output-dir", default=cfg.DEFAULT_OUTPUT_DIR)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    fig_dir = output_dir / cfg.KNEE_FIG_SUBDIR
    fig_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # 1. Inspect + parse capacity
    # ------------------------------------------------------------------ #
    cap_zip = find_zip(data_root, cfg.CAPACITY_ZIP_NAME)
    eis_zip = find_zip(data_root, cfg.EIS_ZIP_NAME)
    print(f"Capacity ZIP: {cap_zip}")
    print(f"EIS ZIP: {eis_zip}")

    with zipfile.ZipFile(cap_zip) as zf:
        n_cap_files = len(_capacity_members(zf))
    with zipfile.ZipFile(eis_zip) as zf:
        n_eis_files = len(_eis_members(zf))
    print(f"Capacity files: {n_cap_files} | EIS files: {n_eis_files}")

    capacity_long = parse_all_capacity(data_root)
    curves = build_soh_curves(capacity_long)

    # ------------------------------------------------------------------ #
    # 2. Knee detection per cell
    # ------------------------------------------------------------------ #
    results = []
    for cell in sorted(curves, key=lambda c: (int(c[:2]), int(c[3:]))):
        r = curves[cell]
        res = detect_knee(cell, r["cycles"], r["soh"])
        res["temperature"] = r["temperature"]
        res["cycles"] = r["cycles"]
        res["soh"] = r["soh"]
        results.append(res)

    # ------------------------------------------------------------------ #
    # 3. Summary statistics
    # ------------------------------------------------------------------ #
    n_reliable = sum(1 for r in results if r["knee_status"] == "KNEE_DETECTED" and r["knee_reliability"] in ("HIGH", "MEDIUM"))
    n_detected_any = sum(1 for r in results if r["knee_status"] in ("KNEE_DETECTED", "AMBIGUOUS_KNEE"))
    n_insufficient = sum(1 for r in results if r["knee_status"] == "INSUFFICIENT_DATA")
    n_eol = sum(1 for r in results if _compute_eol(r["cycles"], r["soh"])["reached"])

    print(f"\nDataset: {cfg.DATASET_NAME}")
    print(f"Number of cells: {len(results)}")
    print(f"Number of capacity records: {len(capacity_long)}")
    print(f"Capacity records per cell: {[r['n_observations'] for r in results]}")
    print(f"Number of EIS files: {n_eis_files}")
    print(f"Cells reaching EOL: {n_eol}")
    print(f"Cells with reliable KP: {n_reliable}")
    print(f"Cells without reliable KP: {len(results) - n_reliable}")
    print(f"Cells with insufficient data: {n_insufficient}")
    print(f"Knee detection method: max-curvature + Bacon-Watts comparison")
    print()

    print(f"{'cell_id':<8} {'n':>4} {'max_cycle':>9} {'min_soh':>8} {'knee_cycle':>10} {'knee_soh':>9} {'knee_status':<18}")
    for r in results:
        kc = "" if not np.isfinite(r["knee_cycle"]) else f"{r['knee_cycle']:.0f}"
        ks = "" if not np.isfinite(r["knee_soh"]) else f"{r['knee_soh']:.3f}"
        print(f"{r['cell_id']:<8} {r['n_observations']:>4} {r['max_cycle']:>9.0f} {r['min_soh']:>8.3f} {kc:>10} {ks:>9} {r['knee_status']:<18}")

    # ------------------------------------------------------------------ #
    # 4. Save CSVs
    # ------------------------------------------------------------------ #
    capacity_long.to_csv(output_dir / cfg.CAPACITY_LONG_FILE, index=False)

    knee_rows = [_build_knee_points_row(r, r["temperature"]) for r in results]
    df_knee = pd.DataFrame(knee_rows)
    df_knee = df_knee[cfg.KNEE_POINTS_COLUMNS]
    df_knee.to_csv(output_dir / cfg.KNEE_POINTS_FILE, index=False)

    summary_cols = [
        "cell_id", "n_observations", "max_cycle", "min_soh", "total_soh_drop",
        "knee_cycle", "knee_soh", "knee_curvature", "knee_status", "knee_reliability",
        "knee_cycle_comparison", "method_agreement", "sweep_detect_frac",
        "sweep_spread_cycles", "accel_ratio",
    ]
    df_summary = pd.DataFrame([{c: r[c] for c in summary_cols if c in r} for r in results])
    df_summary.to_csv(output_dir / cfg.KNEE_SUMMARY_FILE, index=False)

    # ------------------------------------------------------------------ #
    # 5. EIS association
    # ------------------------------------------------------------------ #
    try:
        eis_meta = parse_eis_and_associate(data_root, results)
        eis_meta.to_csv(output_dir / cfg.EIS_METADATA_FILE, index=False)
        print(f"\nEIS metadata rows: {len(eis_meta)}")
    except Exception as exc:
        print(f"\n[warning] EIS association failed: {exc}")

    # ------------------------------------------------------------------ #
    # 6. Figures
    # ------------------------------------------------------------------ #
    for r in results:
        plot_cell(r["cell_id"], r, fig_dir)
    plot_all_degradation(curves, fig_dir)
    plot_knee_summary(results, fig_dir)
    plot_curvature(results, fig_dir)

    print(f"\nSaved {output_dir / cfg.CAPACITY_LONG_FILE}")
    print(f"Saved {output_dir / cfg.KNEE_POINTS_FILE}")
    print(f"Saved {output_dir / cfg.KNEE_SUMMARY_FILE}")
    print(f"Saved {output_dir / cfg.EIS_METADATA_FILE}")
    print(f"Saved figures under {fig_dir}")


if __name__ == "__main__":
    main()
