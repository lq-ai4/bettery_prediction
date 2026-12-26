"""End-of-life (EOL = 80 % SOH) analysis for capacity fade curves."""

from __future__ import annotations

import numpy as np


def nominal_capacity(capacities, n_ref: int = 10) -> float:
    """Nominal capacity = mean of the first ``n_ref`` (or first 10 %) points."""
    caps = np.asarray(capacities, dtype=float).ravel()
    caps = caps[np.isfinite(caps)]
    if caps.size == 0:
        return np.nan
    n = min(n_ref, max(1, int(np.ceil(0.1 * caps.size))))
    return float(np.mean(caps[:n]))


def compute_eol(cycles, capacities, nominal: float | None = None) -> dict:
    """Compute EOL threshold and the cycle at which capacity first falls below it.

    Returns
    -------
    dict with ``nominal``, ``eol_threshold``, ``eol_cycle``, ``eol_reached``,
    ``last_cycle``, ``last_capacity``, ``soh_last``.
    """
    cycles = np.asarray(cycles, dtype=float).ravel()
    caps = np.asarray(capacities, dtype=float).ravel()
    mask = np.isfinite(cycles) & np.isfinite(caps)
    cycles, caps = cycles[mask], caps[mask]
    order = np.argsort(cycles)
    cycles, caps = cycles[order], caps[order]

    if caps.size == 0:
        return {
            "nominal": np.nan, "eol_threshold": np.nan, "eol_cycle": None,
            "eol_reached": False, "last_cycle": None, "last_capacity": np.nan,
            "soh_last": np.nan,
        }

    if nominal is None or not np.isfinite(nominal):
        nominal = nominal_capacity(caps)
    threshold = 0.8 * nominal

    below = np.where(caps < threshold)[0]
    eol_cycle = float(cycles[below[0]]) if below.size else None
    last_cycle = float(cycles[-1])
    last_capacity = float(caps[-1])
    soh_last = last_capacity / nominal if nominal else np.nan

    return {
        "nominal": float(nominal),
        "eol_threshold": float(threshold),
        "eol_cycle": eol_cycle,
        "eol_reached": eol_cycle is not None,
        "last_cycle": last_cycle,
        "last_capacity": last_capacity,
        "soh_last": float(soh_last) if np.isfinite(soh_last) else np.nan,
    }
