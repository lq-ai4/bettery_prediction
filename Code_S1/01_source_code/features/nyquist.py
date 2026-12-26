"""Nyquist-geometry features (prefix ``nyq_``).

``Z_im`` is stored unchanged (true imaginary part); only the geometry uses
``-Z_im`` (the standard Nyquist vertical axis).  Features that cannot be
reliably computed (e.g. no discernible arc / diffusion tail) return NaN; no
semicircle is ever forced onto the data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import LOW_FREQ_TAIL_POINTS
from .utils import calc_zmag


def extract_nyquist_features(df_spectrum: pd.DataFrame) -> dict:
    """Extract Nyquist-geometry features for one spectrum."""
    freq = np.asarray(df_spectrum["freq"], dtype=float)
    z_re = np.asarray(df_spectrum["Z_re"], dtype=float)
    z_im = np.asarray(df_spectrum["Z_im"], dtype=float)
    neg_im = -z_im  # Nyquist vertical axis only

    n = len(freq)
    out = {
        "nyq_Rs_est": np.nan, "nyq_Zre_max": np.nan, "nyq_delta_Zre": np.nan,
        "nyq_max_minus_Zim": np.nan, "nyq_freq_at_max": np.nan,
        "nyq_area": np.nan, "nyq_arc_width": np.nan, "nyq_low_freq_slope": np.nan,
        "nyq_diffusion_angle": np.nan,
        "nyq_Zre_lowfreq": np.nan, "nyq_Zim_lowfreq": np.nan, "nyq_Zmag_lowfreq": np.nan,
        "nyq_Zre_highfreq": np.nan, "nyq_Zim_highfreq": np.nan, "nyq_Zmag_highfreq": np.nan,
    }
    if n == 0:
        return out

    # Rs estimate: Z_re at the point closest to the real axis (min |Z_im|)
    i_min_im = int(np.argmin(np.abs(z_im)))
    out["nyq_Rs_est"] = float(z_re[i_min_im])

    out["nyq_Zre_max"] = float(np.max(z_re))
    out["nyq_delta_Zre"] = float(np.max(z_re) - np.min(z_re))

    i_peak = int(np.argmax(neg_im))
    out["nyq_max_minus_Zim"] = float(neg_im[i_peak])
    out["nyq_freq_at_max"] = float(freq[i_peak])

    # Nyquist "area": trapezoidal area under -Z_im vs Z_re (sorted by Z_re)
    order = np.argsort(z_re)
    zre_s, neg_s = z_re[order], neg_im[order]
    if n > 1:
        _trapz = getattr(np, "trapezoid", None) or np.trapz
        out["nyq_area"] = float(_trapz(neg_s, zre_s))

    # arc width from Rs to the summit
    out["nyq_arc_width"] = float(z_re[i_peak] - z_re[i_min_im])

    # low-frequency tail slope: fit -Z_im = a*Z_re + b on the lowest points
    k = min(int(LOW_FREQ_TAIL_POINTS), n)
    tail_idx = np.argsort(freq)[:k]  # lowest frequencies (sorted desc -> first k)
    if k >= 2:
        a, _ = np.polyfit(z_re[tail_idx], neg_im[tail_idx], 1)
        out["nyq_low_freq_slope"] = float(a)
        out["nyq_diffusion_angle"] = float(np.degrees(np.arctan(a)))

    i_low = int(np.argmin(freq))
    i_high = int(np.argmax(freq))
    out["nyq_Zre_lowfreq"] = float(z_re[i_low])
    out["nyq_Zim_lowfreq"] = float(z_im[i_low])
    out["nyq_Zmag_lowfreq"] = float(calc_zmag(z_re[i_low], z_im[i_low]))
    out["nyq_Zre_highfreq"] = float(z_re[i_high])
    out["nyq_Zim_highfreq"] = float(z_im[i_high])
    out["nyq_Zmag_highfreq"] = float(calc_zmag(z_re[i_high], z_im[i_high]))

    return out
