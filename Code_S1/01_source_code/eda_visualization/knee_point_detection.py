"""Knee-point detection algorithms for battery capacity fade curves.

Two independent methods are implemented:

* Method A (Bacon-Watts): two-segment linear fit minimising residual sum of
  squares; the knee is the optimal split point.
* Method B (max curvature): Savitzky-Golay smoothing followed by curvature
  maximum on the (cycle, capacity) trajectory.

Both return a common dict so the caller can compare them.  Reliability checks
are performed (edge knee -> "no reliable knee point").
"""

from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

MIN_POINTS = 20  # below this, knee detection is flagged "insufficient data"


def _prepare(cycles, capacities) -> tuple[np.ndarray, np.ndarray]:
    cycles = np.asarray(cycles, dtype=float).ravel()
    caps = np.asarray(capacities, dtype=float).ravel()
    mask = np.isfinite(cycles) & np.isfinite(caps)
    cycles, caps = cycles[mask], caps[mask]
    order = np.argsort(cycles)
    return cycles[order], caps[order]


def detect_knee_point_bacon_watts(cycles, capacities) -> dict:
    """Bacon-Watts two-segment linear fit knee detection.

    Returns
    -------
    dict with keys ``knee_cycle``, ``knee_capacity``, ``slope_before``,
    ``slope_after``, ``r_squared``, ``converged``, ``n_points``.
    """
    cycles, caps = _prepare(cycles, capacities)
    n = len(caps)
    result = {
        "knee_cycle": None,
        "knee_capacity": None,
        "slope_before": np.nan,
        "slope_after": np.nan,
        "r_squared": np.nan,
        "converged": False,
        "n_points": n,
    }
    if n < 3:
        return result

    best = None
    for i in range(1, n - 1):  # interior split points only
        x1, y1 = cycles[:i], caps[:i]
        x2, y2 = cycles[i:], caps[i:]
        if len(x1) < 2 or len(x2) < 2:
            continue
        a1, b1 = np.polyfit(x1, y1, 1)
        a2, b2 = np.polyfit(x2, y2, 1)
        rss = float(np.sum((y1 - (a1 * x1 + b1)) ** 2) + np.sum((y2 - (a2 * x2 + b2)) ** 2))
        if best is None or rss < best["rss"]:
            best = {"i": i, "rss": rss, "a1": a1, "b1": b1, "a2": a2, "b2": b2}

    if best is None:
        return result

    # two-segment model R^2
    x1, y1 = cycles[: best["i"]], caps[: best["i"]]
    x2, y2 = cycles[best["i"] :], caps[best["i"] :]
    yhat = np.concatenate([best["a1"] * x1 + best["b1"], best["a2"] * x2 + best["b2"]])
    ss_res = float(np.sum((caps - yhat) ** 2))
    ss_tot = float(np.sum((caps - caps.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    result.update(
        {
            "knee_cycle": float(cycles[best["i"]]),
            "knee_capacity": float(caps[best["i"]]),
            "slope_before": float(best["a1"]),
            "slope_after": float(best["a2"]),
            "r_squared": r2,
            "converged": True,
        }
    )
    return result


def detect_knee_point_max_curvature(cycles, capacities, smooth_window: int = 5) -> dict:
    """Maximum-curvature knee detection on a smoothed (cycle, capacity) curve.

    Returns
    -------
    dict with keys ``knee_cycle``, ``knee_capacity``, ``curvature_at_knee``,
    ``smooth_window``, ``n_points``.
    """
    cycles, caps = _prepare(cycles, capacities)
    n = len(caps)
    result = {
        "knee_cycle": None,
        "knee_capacity": None,
        "curvature_at_knee": np.nan,
        "smooth_window": smooth_window,
        "n_points": n,
    }
    if n < 5:
        return result

    w = int(smooth_window)
    if w % 2 == 0:
        w += 1
    w = int(np.clip(w, 3, n if n % 2 == 1 else n - 1))
    if w < 3 or n < w:
        return result

    y = savgol_filter(caps, w, polyorder=2, mode="interp")
    x = cycles

    dy = np.gradient(y, x)
    ddy = np.gradient(dy, x)
    denom = np.power(1.0 + dy ** 2, 1.5)
    curvature = np.abs(ddy) / np.where(denom == 0, np.inf, denom)

    # Ignore the very first / last two points (boundary artefacts).
    if n > 4:
        curvature = curvature.copy()
        curvature[:2] = 0.0
        curvature[-2:] = 0.0

    idx = int(np.argmax(curvature))
    result.update(
        {
            "knee_cycle": float(x[idx]),
            "knee_capacity": float(y[idx]),
            "curvature_at_knee": float(curvature[idx]),
        }
    )
    return result


def reliability_check(knee_cycle, cycles) -> bool:
    """Return False when the knee is too close to either edge (unreliable)."""
    if knee_cycle is None:
        return False
    cycles = np.asarray(cycles, dtype=float).ravel()
    cycles = cycles[np.isfinite(cycles)]
    if cycles.size < 3:
        return False
    lo, hi = float(cycles.min()), float(cycles.max())
    span = hi - lo
    if span == 0:
        return False
    # knee within the first/last 10% of the cycle range is treated as unreliable
    return lo + 0.10 * span <= knee_cycle <= hi - 0.10 * span


def classify_degradation(slope_before: float, slope_after: float, knee_detected: bool) -> str:
    """Classify degradation as linear / two-stage / multi-stage (heuristic)."""
    if not knee_detected or not (np.isfinite(slope_before) and np.isfinite(slope_after)):
        return "linear"
    # both slopes are typically negative; "acceleration" = slope gets steeper
    ratio = abs(slope_after / slope_before) if slope_before != 0 else np.nan
    if np.isfinite(ratio) and ratio >= 1.5 and abs(slope_after) > abs(slope_before):
        return "two-stage"
    return "linear"
