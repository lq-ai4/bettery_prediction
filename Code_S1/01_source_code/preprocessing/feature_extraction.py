"""Direct EIS feature extraction (statistical / Nyquist / band / fixed-frequency).

Every function takes the *cleaned, sorted* (freq, Z_re, Z_im) of one spectrum
and returns a flat dict of prefixed features.  Features that cannot be
reliably computed return NaN (never fabricated).

Feature groups (prefixes):
    stat_   statistical descriptors of Z_re / Z_im / |Z| / phase
    nyq_    Nyquist geometry
    band_   per-frequency-band descriptors
    f_      fixed-frequency point features
"""

from __future__ import annotations

import numpy as np

from . import config, eis_utils


# --------------------------------------------------------------------------- #
# Statistical
# --------------------------------------------------------------------------- #
_STAT_NAMES = ["mean", "std", "min", "max", "median", "range", "q25", "q75", "iqr"]


def _stat_descriptors(x: np.ndarray) -> dict:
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


def statistical_features(freq, z_re, z_im) -> dict:
    """Statistical descriptors of Z_re, Z_im, |Z|, phase (deg)."""
    z_re = np.asarray(z_re, dtype=float)
    z_im = np.asarray(z_im, dtype=float)
    mag = eis_utils.z_mag(z_re, z_im)
    pha = eis_utils.phase_deg(z_re, z_im)

    out = {}
    for label, arr in [("Zre", z_re), ("Zim", z_im), ("Zmag", mag), ("phase", pha)]:
        for stat, val in _stat_descriptors(arr).items():
            out[f"stat_{label}_{stat}"] = val
    return out


# --------------------------------------------------------------------------- #
# Nyquist geometry
# --------------------------------------------------------------------------- #
def nyquist_features(freq, z_re, z_im) -> dict:
    """Nyquist-plot geometry features (robust, no forced semicircle)."""
    freq = np.asarray(freq, dtype=float)
    z_re = np.asarray(z_re, dtype=float)
    z_im = np.asarray(z_im, dtype=float)
    neg_im = -z_im

    n = len(freq)
    out = {
        "nyq_Rs_est": np.nan, "nyq_Zre_max": np.nan, "nyq_delta_Zre": np.nan,
        "nyq_max_minus_Zim": np.nan, "nyq_freq_at_max_minus_Zim": np.nan,
        "nyq_area": np.nan, "nyq_arc_width": np.nan, "nyq_low_freq_slope": np.nan,
        "nyq_diffusion_angle_deg": np.nan,
        "nyq_Zre_lowfreq": np.nan, "nyq_Zim_lowfreq": np.nan, "nyq_Zmag_lowfreq": np.nan,
        "nyq_Zre_highfreq": np.nan, "nyq_Zim_highfreq": np.nan, "nyq_Zmag_highfreq": np.nan,
    }
    if n == 0:
        return out

    # Rs estimate: Z_re at the point of minimum |Z_im| (closest to real axis)
    i_min_im = int(np.argmin(np.abs(z_im)))
    out["nyq_Rs_est"] = float(z_re[i_min_im])

    out["nyq_Zre_max"] = float(np.max(z_re))
    out["nyq_delta_Zre"] = float(np.max(z_re) - np.min(z_re))

    i_peak = int(np.argmax(neg_im))
    out["nyq_max_minus_Zim"] = float(neg_im[i_peak])
    out["nyq_freq_at_max_minus_Zim"] = float(freq[i_peak])

    # Nyquist "area": trapezoidal area under -Z_im vs Z_re (sorted by Z_re)
    order = np.argsort(z_re)
    zre_s, neg_s = z_re[order], neg_im[order]
    if n > 1:
        _trapz = getattr(np, "trapezoid", None) or np.trapz
        out["nyq_area"] = float(_trapz(neg_s, zre_s))

    # arc width from Rs to the summit
    out["nyq_arc_width"] = float(z_re[i_peak] - z_re[i_min_im])

    # low-frequency tail slope: fit -Z_im = a*Z_re + b on the lowest points
    k = min(config.LOW_FREQ_TAIL_POINTS, n)
    tail_idx = np.argsort(freq)[:k]  # lowest frequencies (sorted desc -> first k)
    if k >= 2:
        a, b = np.polyfit(z_re[tail_idx], neg_im[tail_idx], 1)
        out["nyq_low_freq_slope"] = float(a)
        out["nyq_diffusion_angle_deg"] = float(np.degrees(np.arctan(a)))

    i_low = int(np.argmin(freq))
    i_high = int(np.argmax(freq))
    out["nyq_Zre_lowfreq"] = float(z_re[i_low])
    out["nyq_Zim_lowfreq"] = float(z_im[i_low])
    out["nyq_Zmag_lowfreq"] = float(np.hypot(z_re[i_low], z_im[i_low]))
    out["nyq_Zre_highfreq"] = float(z_re[i_high])
    out["nyq_Zim_highfreq"] = float(z_im[i_high])
    out["nyq_Zmag_highfreq"] = float(np.hypot(z_re[i_high], z_im[i_high]))

    return out


# --------------------------------------------------------------------------- #
# Frequency band
# --------------------------------------------------------------------------- #
def band_features(freq, z_re, z_im) -> dict:
    """Per-band descriptors using config.FREQUENCY_BANDS."""
    freq = np.asarray(freq, dtype=float)
    z_re = np.asarray(z_re, dtype=float)
    z_im = np.asarray(z_im, dtype=float)
    mag = eis_utils.z_mag(z_re, z_im)
    pha = eis_utils.phase_deg(z_re, z_im)

    out = {}
    for band_name, (lo, hi) in config.FREQUENCY_BANDS.items():
        mask = np.ones(len(freq), dtype=bool)
        if lo is not None:
            mask &= freq >= lo
        if hi is not None:
            mask &= freq < hi
        if mask.sum() == 0:
            for metric in ("mean_Zre", "mean_Zim", "mean_Zmag", "mean_phase",
                           "std_Zre", "std_Zim", "std_Zmag", "delta_Zre", "delta_Zim"):
                out[f"band_{band_name}_{metric}"] = np.nan
            continue
        fr = freq[mask]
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


# --------------------------------------------------------------------------- #
# Fixed-frequency point features
# --------------------------------------------------------------------------- #
def fixed_frequency_features(freq, z_re, z_im) -> dict:
    """Z_re/Z_im/|Z|/phase at config.FIXED_FREQUENCIES_HZ (nearest with tolerance)."""
    freq = np.asarray(freq, dtype=float)
    z_re = np.asarray(z_re, dtype=float)
    z_im = np.asarray(z_im, dtype=float)
    mag = eis_utils.z_mag(z_re, z_im)
    pha = eis_utils.phase_deg(z_re, z_im)

    out = {}
    for f_target in config.FIXED_FREQUENCIES_HZ:
        tag = f"{f_target:g}Hz"
        for label, arr in [("Zre", z_re), ("Zim", z_im), ("Zmag", mag), ("phase", pha)]:
            val, actual, err = eis_utils.nearest_frequency_feature(
                freq, arr, f_target, config.FREQUENCY_TOLERANCE_REL
            )
            out[f"f_{tag}_{label}"] = val
            out[f"f_{tag}_actual_freq"] = actual
            out[f"f_{tag}_freq_error"] = err
    return out


FEATURE_GROUP_FUNCS = {
    "statistical": statistical_features,
    "nyquist": nyquist_features,
    "frequency_band": band_features,
    "fixed_frequency": fixed_frequency_features,
}


def extract_direct_features(freq, z_re, z_im) -> dict:
    """Extract all direct (non-ECM) EIS features for one spectrum."""
    out = {}
    for fn in FEATURE_GROUP_FUNCS.values():
        out.update(fn(freq, z_re, z_im))
    return out
