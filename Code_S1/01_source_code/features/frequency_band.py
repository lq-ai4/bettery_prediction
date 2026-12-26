"""Per-frequency-band descriptors (prefix ``band_``).

Band boundaries live in ``config.FREQUENCY_BANDS`` (not hard-coded here).  These
are *engineering frequency bins* only and must NOT be equated with fixed
electrochemical processes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import FREQUENCY_BANDS
from .utils import calc_phase, calc_zmag


def extract_band_features(df_spectrum: pd.DataFrame) -> dict:
    """Extract per-band descriptors for one spectrum."""
    freq = np.asarray(df_spectrum["freq"], dtype=float)
    z_re = np.asarray(df_spectrum["Z_re"], dtype=float)
    z_im = np.asarray(df_spectrum["Z_im"], dtype=float)
    mag = calc_zmag(z_re, z_im)
    pha = calc_phase(z_re, z_im, degrees=True)

    out = {}
    for band_name, (lo, hi) in FREQUENCY_BANDS.items():
        mask = np.ones(len(freq), dtype=bool)
        if lo is not None:
            mask &= freq >= lo
        if hi is not None:
            mask &= freq < hi

        metrics = ("mean_Zre", "mean_Zim", "mean_Zmag", "mean_phase",
                   "std_Zre", "std_Zim", "std_Zmag", "delta_Zre", "delta_Zim")
        if mask.sum() == 0:
            for m in metrics:
                out[f"band_{band_name}_{m}"] = np.nan
            continue

        re, im = z_re[mask], z_im[mask]
        mg, ph = mag[mask], pha[mask]
        out[f"band_{band_name}_mean_Zre"] = float(np.mean(re))
        out[f"band_{band_name}_mean_Zim"] = float(np.mean(im))
        out[f"band_{band_name}_mean_Zmag"] = float(np.mean(mg))
        out[f"band_{band_name}_mean_phase"] = float(np.mean(ph))
        out[f"band_{band_name}_std_Zre"] = float(np.std(re, ddof=1)) if len(re) > 1 else 0.0
        out[f"band_{band_name}_std_Zim"] = float(np.std(im, ddof=1)) if len(im) > 1 else 0.0
        out[f"band_{band_name}_std_Zmag"] = float(np.std(mg, ddof=1)) if len(mg) > 1 else 0.0
        out[f"band_{band_name}_delta_Zre"] = float(np.max(re) - np.min(re))
        out[f"band_{band_name}_delta_Zim"] = float(np.max(im) - np.min(im))
    return out
