"""Configuration for the Stanford 22-cell EIS preprocessing pipeline.

All tunable quantities (frequency bands, fixed-frequency targets, ECM bounds,
fitting settings) live here so they are not hard-coded inside functions.
"""

from __future__ import annotations

# --------------------------------------------------------------------------- #
# Metadata constants inferred from the OSF dataset structure
# --------------------------------------------------------------------------- #
# The EIS filename encodes the *measurement* temperature (t-10/t0/t10/t25/t45).
# The OSF capacity files are named "CD_t25_*.xlsx" / "CDS_t25_*.xlsx", i.e.
# every cell was AGED at 25 degC.  This is an inference from file naming, not a
# value stored inside the EIS files themselves.
AGING_TEMPERATURE_DEGC = 25.0

# SOH reference capacity definition:
#   Q_reference = discharge capacity (Ah) of the cell at aging_stage == 0 (day 0)
SOH_REFERENCE_STAGE = 0.0

# --------------------------------------------------------------------------- #
# Frequency bands (engineering bins, NOT a physical mechanism mapping)
# --------------------------------------------------------------------------- #
# Bands are [low, high) in Hz.  "very_low" has no lower bound, "very_high" no
# upper bound.  These are descriptive bins only; they must not be equated with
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
# (0.1, 1, 10, 100, 1000 Hz).
FIXED_FREQUENCIES_HZ = [0.1, 1.0, 10.0, 100.0, 1000.0]

# Relative tolerance for nearest-frequency matching (e.g. 0.02 = 2%).
FREQUENCY_TOLERANCE_REL = 0.02

# --------------------------------------------------------------------------- #
# ECM fitting
# --------------------------------------------------------------------------- #
# The Stanford spectra exhibit a large high-frequency inductive tail
# (Z_im > 0 above ~100 Hz, up to ~+4.5 Ohm at 7 kHz).  A series inductance L
# is therefore included in both models.  Models:
# Model 1: Rs + jwL + (Rct || CPE) + semi-infinite Warburg
#   params (fitting order): Rs, log10(L), Rct, log10(Q), alpha, sigma_w
# Model 2: Rs + jwL + (R1||CPE1) + (R2||CPE2) + semi-infinite Warburg
#   params: Rs, log10(L), R1, log10(Q1), alpha1, R2, log10(Q2), alpha2, sigma_w
# L and Q are fitted in log10 space for numerical stability; reported in linear
# units.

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

# Number of random restarts in addition to the smart initial guess.
ECM_MULTISTART = 3
ECM_MAX_NFEV = 4000

# Frequency range used for ECM fitting (Hz).  We fit the whole measured range.
ECM_FIT_FREQ_MIN = None
ECM_FIT_FREQ_MAX = None

# Number of lowest-frequency points used for the Warburg/low-frequency slope.
LOW_FREQ_TAIL_POINTS = 4

# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
MISSING = "/"
