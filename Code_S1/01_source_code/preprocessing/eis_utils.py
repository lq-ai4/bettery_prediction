"""Low-level EIS math utilities: complex impedance, phase, frequency helpers.

Sign convention: the dataset stores ``ImZ`` as the true imaginary part of the
complex impedance ``Z = Z_re + j*Z_im`` (negative = capacitive).  These helpers
never flip the sign; Nyquist plots use ``-Z_im`` separately at plot time.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- #
# Basic quantities
# --------------------------------------------------------------------------- #
def omega(freq: np.ndarray) -> np.ndarray:
    """Angular frequency omega = 2*pi*f (rad/s)."""
    return 2.0 * np.pi * np.asarray(freq, dtype=float)


def z_mag(z_re: np.ndarray, z_im: np.ndarray) -> np.ndarray:
    """Magnitude |Z| = sqrt(Z_re^2 + Z_im^2)."""
    return np.sqrt(np.asarray(z_re) ** 2 + np.asarray(z_im) ** 2)


def phase_deg(z_re: np.ndarray, z_im: np.ndarray) -> np.ndarray:
    """Phase in degrees (atan2 convention), output in [-180, 180]."""
    return np.degrees(np.arctan2(np.asarray(z_im), np.asarray(z_re)))


def z_complex(z_re: np.ndarray, z_im: np.ndarray) -> np.ndarray:
    return np.asarray(z_re, dtype=float) + 1j * np.asarray(z_im, dtype=float)


# --------------------------------------------------------------------------- #
# Circuit element impedance
# --------------------------------------------------------------------------- #
def z_cpe(freq: np.ndarray, q: float, alpha: float) -> np.ndarray:
    """CPE impedance: Z_CPE = 1 / (Q * (j*omega)^alpha)."""
    w = omega(freq)
    return 1.0 / (q * (1j * w) ** alpha)


def z_warburg_semi_infinite(freq: np.ndarray, sigma: float) -> np.ndarray:
    """Semi-infinite Warburg: Z_W = sigma / sqrt(j*omega).

    Equivalently sigma * (1 - 1j) / sqrt(2*omega), a 45-degree line in Nyquist.
    """
    w = omega(freq)
    return sigma / np.sqrt(1j * w)


def z_parallel(z1: np.ndarray, z2: np.ndarray) -> np.ndarray:
    """Parallel combination of two complex impedances."""
    return z1 * z2 / (z1 + z2)


# --------------------------------------------------------------------------- #
# Frequency helpers
# --------------------------------------------------------------------------- #
def nearest_frequency_feature(
    freq: np.ndarray,
    value: np.ndarray,
    target_freq: float,
    tolerance_rel: float = 0.02,
) -> tuple[float, float, float]:
    """Return (feature_value, actual_freq, frequency_error) nearest to a target.

    ``frequency_error`` = actual_freq - target_freq (Hz).  If no point is within
    ``tolerance_rel`` of the target, returns (NaN, NaN, NaN) -- we never silently
    use a far-away frequency point.
    """
    freq = np.asarray(freq, dtype=float)
    value = np.asarray(value, dtype=float)
    if freq.size == 0:
        return np.nan, np.nan, np.nan
    dist = np.abs(freq - target_freq)
    i = int(np.argmin(dist))
    actual = float(freq[i])
    if abs(actual - target_freq) > tolerance_rel * target_freq:
        return np.nan, np.nan, np.nan
    return float(value[i]), actual, float(actual - target_freq)


# --------------------------------------------------------------------------- #
# Effective time constant of an R || CPE element
# --------------------------------------------------------------------------- #
def rcpe_tau_effective(r: float, q: float, alpha: float) -> float:
    """Effective time constant of R||CPE (Brug et al. formulation).

    tau_eff = (R * Q)^(1/alpha),  C_eff = Q^(1/alpha) * R^((1-alpha)/alpha).
    This is the correct effective time constant for a CPE; ``tau = R*Q`` is
    dimensionally wrong for a CPE.
    """
    if r <= 0 or q <= 0 or alpha <= 0:
        return np.nan
    return float((r * q) ** (1.0 / alpha))


def rcpe_char_frequency(r: float, q: float, alpha: float) -> float:
    """Characteristic frequency f = 1/(2*pi*tau_eff) of an R||CPE element."""
    tau = rcpe_tau_effective(r, q, alpha)
    if not np.isfinite(tau) or tau <= 0:
        return np.nan
    return float(1.0 / (2.0 * np.pi * tau))
