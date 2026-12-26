"""Fixed-frequency point features (prefix ``f_``).

No interpolation is performed: the nearest measured frequency is used.  If the
nearest point is farther than the tolerance, the feature is NaN (we never use a
far-away frequency silently).  ``actual_freq`` and ``error`` are recorded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import FIXED_FREQUENCIES_HZ, FREQUENCY_TOLERANCE_REL
from .utils import calc_phase, calc_zmag


def extract_nearest_frequency_feature(
    df_spectrum: pd.DataFrame, target_freq: float, tolerance: float
) -> tuple[float, float, float]:
    """Return (value, actual_freq, frequency_error) for the nearest point.

    ``value`` is the impedance magnitude |Z| at the nearest frequency.
    """
    freq = np.asarray(df_spectrum["freq"], dtype=float)
    z_re = np.asarray(df_spectrum["Z_re"], dtype=float)
    z_im = np.asarray(df_spectrum["Z_im"], dtype=float)
    if freq.size == 0:
        return np.nan, np.nan, np.nan
    i = int(np.argmin(np.abs(freq - target_freq)))
    actual = float(freq[i])
    if abs(actual - target_freq) > tolerance * target_freq:
        return np.nan, np.nan, np.nan
    return float(calc_zmag(z_re[i], z_im[i])), actual, float(actual - target_freq)


def extract_fixed_frequency_features(df_spectrum: pd.DataFrame) -> dict:
    """Extract Z_re/Z_im/Zmag/phase at fixed target frequencies."""
    freq = np.asarray(df_spectrum["freq"], dtype=float)
    z_re = np.asarray(df_spectrum["Z_re"], dtype=float)
    z_im = np.asarray(df_spectrum["Z_im"], dtype=float)
    mag = calc_zmag(z_re, z_im)
    pha = calc_phase(z_re, z_im, degrees=True)

    out = {}
    for f_target in FIXED_FREQUENCIES_HZ:
        tag = f"{f_target:g}Hz"
        dist = np.abs(freq - f_target)
        if dist.size == 0:
            i = None
        else:
            i = int(np.argmin(dist))
        if i is None or dist[i] > FREQUENCY_TOLERANCE_REL * f_target:
            for key in ("Zre", "Zim", "Zmag", "phase"):
                out[f"f_{tag}_{key}"] = np.nan
            out[f"f_{tag}_actual_freq"] = np.nan
            out[f"f_{tag}_error"] = np.nan
            continue
        actual = float(freq[i])
        out[f"f_{tag}_Zre"] = float(z_re[i])
        out[f"f_{tag}_Zim"] = float(z_im[i])
        out[f"f_{tag}_Zmag"] = float(mag[i])
        out[f"f_{tag}_phase"] = float(pha[i])
        out[f"f_{tag}_actual_freq"] = actual
        out[f"f_{tag}_error"] = float(actual - f_target)
    return out
