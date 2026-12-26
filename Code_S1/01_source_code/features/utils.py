"""Low-level EIS math utilities used by the feature modules.

Sign convention: ``Z_im`` is the true imaginary part of ``Z = Z_re + j*Z_im``
(negative = capacitive).  Helpers here never flip the sign; Nyquist plots use
``-Z_im`` separately at plot time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Basic quantities
# --------------------------------------------------------------------------- #
def calc_zmag(z_re, z_im) -> np.ndarray:
    """|Z| = sqrt(Z_re^2 + Z_im^2)."""
    return np.sqrt(np.asarray(z_re, dtype=float) ** 2 + np.asarray(z_im, dtype=float) ** 2)


def calc_phase(z_re, z_im, degrees: bool = True) -> np.ndarray:
    """Phase of the complex impedance (atan2), in degrees or radians."""
    ph = np.arctan2(np.asarray(z_im, dtype=float), np.asarray(z_re, dtype=float))
    return np.degrees(ph) if degrees else ph


def safe_numeric(series) -> pd.Series:
    """Coerce a series to float, mapping non-numeric to NaN."""
    return pd.to_numeric(series, errors="coerce")


def sort_by_frequency(df: pd.DataFrame, ascending: bool = False) -> pd.DataFrame:
    """Sort an EIS spectrum DataFrame by frequency (default high -> low)."""
    return df.sort_values("freq", ascending=ascending).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Complex impedance utilities
# --------------------------------------------------------------------------- #
def omega(freq) -> np.ndarray:
    """Angular frequency omega = 2*pi*f (rad/s)."""
    return 2.0 * np.pi * np.asarray(freq, dtype=float)


def z_cpe(freq, q: float, alpha: float) -> np.ndarray:
    """CPE impedance: Z_CPE = 1 / (Q * (j*omega)^alpha)."""
    w = omega(freq)
    return 1.0 / (q * (1j * w) ** alpha)


def z_warburg(freq, sigma: float) -> np.ndarray:
    """Semi-infinite Warburg: Z_W = sigma / sqrt(j*omega) = sigma(1-j)/sqrt(2w)."""
    w = omega(freq)
    return sigma / np.sqrt(1j * w)


def z_parallel(z1, z2) -> np.ndarray:
    """Parallel combination of two complex impedances."""
    return np.asarray(z1) * np.asarray(z2) / (np.asarray(z1) + np.asarray(z2))


# --------------------------------------------------------------------------- #
# Model selection criteria
# --------------------------------------------------------------------------- #
def aic(n: int, rss: float, k: int) -> float:
    """Akaike information criterion (Gaussian): n*ln(RSS/n) + 2k."""
    return n * np.log(rss / n) + 2.0 * k


def bic(n: int, rss: float, k: int) -> float:
    """Bayesian information criterion: n*ln(RSS/n) + k*ln(n)."""
    return n * np.log(rss / n) + k * np.log(n)


# --------------------------------------------------------------------------- #
# Effective time constant of R || CPE
# --------------------------------------------------------------------------- #
def rcpe_tau_effective(r: float, q: float, alpha: float) -> float:
    """tau_eff = (R*Q)^(1/alpha)  (Brug et al. formulation for R||CPE)."""
    if r <= 0 or q <= 0 or alpha <= 0:
        return np.nan
    return float((r * q) ** (1.0 / alpha))


def rcpe_char_frequency(r: float, q: float, alpha: float) -> float:
    """Characteristic frequency f = 1/(2*pi*tau_eff)."""
    tau = rcpe_tau_effective(r, q, alpha)
    if not np.isfinite(tau) or tau <= 0:
        return np.nan
    return float(1.0 / (2.0 * np.pi * tau))
