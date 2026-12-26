"""Global configuration for the Stanford 22-cell EIS preprocessing pipeline.

All tunable quantities (excluded cells, frequency bands, fixed-frequency
targets, ECM bounds, fitting settings) live here so they are not hard-coded
inside feature functions.
"""

from __future__ import annotations

# --------------------------------------------------------------------------- #
# Cell selection
# --------------------------------------------------------------------------- #
# Official paper uses 22 valid cells out of S1..S24; S2 and S18 are excluded.
# Kept configurable (override via --exclude-cells).
EXCLUDED_CELLS = ["S2", "S18"]

# --------------------------------------------------------------------------- #
# Metadata constants inferred from the OSF dataset structure
# --------------------------------------------------------------------------- #
# EIS filename encodes the *measurement* temperature (t-10/t0/t10/t25/t45).
# OSF capacity files are named "CD_t25_*.xlsx" / "CDS_t25_*.xlsx", i.e. every
# cell was AGED at 25 degC.  Inference from file naming, not a stored field.
AGING_TEMPERATURE_DEGC = 25.0

# SOH reference: Q_reference = discharge capacity at aging_stage == day 0.
SOH_REFERENCE_STAGE = 0.0

# --------------------------------------------------------------------------- #
# Frequency bands (engineering bins, NOT a physical mechanism mapping)
# --------------------------------------------------------------------------- #
# Bands are [low, high) in Hz.  "very_low" has no lower bound, "very_high" no
# upper bound.  These are descriptive bins only; they must NOT be equated with
# ohmic / SEI / charge-transfer / diffusion processes.
FREQUENCY_BANDS = {
    "very_high": (1000.0, None),
    "high": (100.0, 1000.0),
    "medium": (10.0, 100.0),
    "low": (1.0, 10.0),
    "very_low": (None, 1.0),
}

# Fixed-frequency targets for single/dual-frequency feature extraction (Hz).
# These exact values exist in BOTH frequency grids of the dataset
# (0.1, 1, 10, 100, 1000 Hz).  Values present only in the 24-point grid
# (0.01, 0.02, 0.04, 0.07) are intentionally not forced.
FIXED_FREQUENCIES_HZ = [0.1, 1.0, 10.0, 100.0, 1000.0]

# Relative tolerance for nearest-frequency matching (e.g. 0.02 = 2%).
FREQUENCY_TOLERANCE_REL = 0.02

# Number of lowest-frequency points used for the Warburg/low-frequency slope.
LOW_FREQ_TAIL_POINTS = 4

# --------------------------------------------------------------------------- #
# ECM fitting
# --------------------------------------------------------------------------- #
# Model 1 (Randles+L):   Rs + jwL + (Rct || CPE) + semi-infinite Warburg
#   fitting order: Rs, log10(L), Rct, log10(Q), alpha, sigma_w
# Model 2 (two-arc+L):   Rs + jwL + (R1||CPE1) + (R2||CPE2) + Warburg
#   fitting order: Rs, log10(L), R1, log10(Q1), alpha1, R2, log10(Q2), alpha2, sigma_w
# L and Q are fitted in log10 space for numerical stability; reported linear.
RANDLES_BOUNDS = {
    "Rs": (1e-6, 20.0),
    "log10_L": (-9.0, -1.0),   # 1e-9 .. 0.1 H
    "Rct": (1e-6, 200.0),
    "log10_Q": (-9.0, 1.0),
    "alpha": (0.3, 1.0),
    "sigma_w": (0.0, 200.0),
}

TWO_RC_BOUNDS = {
    "Rs": (1e-6, 20.0),
    "log10_L": (-9.0, -1.0),
    "R1": (1e-6, 200.0),
    "log10_Q1": (-9.0, 1.0),
    "alpha1": (0.3, 1.0),
    "R2": (1e-6, 200.0),
    "log10_Q2": (-9.0, 1.0),
    "alpha2": (0.3, 1.0),
    "sigma_w": (0.0, 200.0),
}

ECM_MULTISTART = 3
ECM_MAX_NFEV = 4000

# Outlier sanity check: physical resistance must be >= 0 and impedance below
# this magnitude (data range is ~1..35 Ohm, so 500 Ohm is a loose bound).
OUTLIER_Z_MAG_MAX = 500.0
