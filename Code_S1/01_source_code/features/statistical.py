"""Statistical descriptors of Z_re / Z_im / |Z| / phase (prefix ``stat_``)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import calc_phase, calc_zmag

_STAT_NAMES = ["mean", "std", "min", "max", "median", "range", "q25", "q75", "iqr"]


def _descriptors(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {n: np.nan for n in _STAT_NAMES}
    q25, q75 = np.percentile(x, [25, 75])
    return {
        "mean": float(np.mean(x)),
        "std": float(np.std(x, ddof=1)) if x.size > 1 else 0.0,
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "median": float(np.median(x)),
        "range": float(np.max(x) - np.min(x)),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
    }


def extract_statistical_features(df_spectrum: pd.DataFrame) -> dict:
    """Extract statistical descriptors for one EIS spectrum.

    Parameters
    ----------
    df_spectrum:
        DataFrame with columns ``freq, Z_re, Z_im`` (one full spectrum).

    Returns
    -------
    dict with ``stat_{quantity}_{statistic}`` keys.
    """
    z_re = np.asarray(df_spectrum["Z_re"], dtype=float)
    z_im = np.asarray(df_spectrum["Z_im"], dtype=float)
    mag = calc_zmag(z_re, z_im)
    pha = calc_phase(z_re, z_im, degrees=True)

    out = {}
    for label, arr in [("Zre", z_re), ("Zim", z_im), ("Zmag", mag), ("phase", pha)]:
        for stat, val in _descriptors(arr).items():
            out[f"stat_{label}_{stat}"] = val
    return out
