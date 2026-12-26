"""Configuration for the Zhang 2020 knee-point detection pipeline.

Zhang et al. (2020), Nature Communications 11, 1706.
Data: https://doi.org/10.5281/zenodo.3633835

Dataset structure (verified by reading the actual ZIP contents):
  * ``Capacity data.zip`` -> 12 ``Data_Capacity_{T}C{NN}.txt`` files (T in
    {25,35,45}), i.e. 12 cells.  Two raw formats exist:
      - 4 columns: time/s, cycle number, ox/red, Capacity/mA.h
      - 6 columns: time/s, cycle number, ox/red, Ewe/V, I/mA, Capacity/mA.h
    ``ox/red`` = 1 (charge / oxidation) and 0 (discharge / reduction); the
    **discharge capacity** per cycle is ``max(Capacity)`` over the ``ox/red==0``
    half-cycle.
  * ``EIS data.zip`` -> 88 ``EIS_state_{I..IX}_{T}C{NN}.txt`` files covering
    13 cells (12 with capacity data + ``25C42`` which is EIS-only).  Columns:
    time/s, cycle number, freq/Hz, Re(Z)/Ohm, -Im(Z)/Ohm, |Z|/Ohm, Phase/deg.
    EIS ``cycle number`` is **1-indexed** (capacity is 0-indexed), so
    ``capacity_cycle = eis_cycle - 1``.

SOH convention (documented, not a guess):
    ``SOH(n) = Q_discharge(n) / Q_ref``, ``Q_ref = Q_discharge(cycle 0)``
    (the cell's own initial discharge capacity).
"""

from __future__ import annotations

# --------------------------------------------------------------------------- #
# Dataset identity
# --------------------------------------------------------------------------- #
DATASET_NAME = "Zhang2020"
CAPACITY_ZIP_NAME = "Capacity data.zip"
EIS_ZIP_NAME = "EIS data.zip"

# --------------------------------------------------------------------------- #
# Capacity parsing
# --------------------------------------------------------------------------- #
# ox/red value that corresponds to the discharge (reduction) half-cycle.
DISCHARGE_OX_RED = 0

# Capacity unit in the raw files (confirmed from the header ``Capacity/mA.h``).
CAPACITY_UNIT = "mAh"

# SOH reference: Q_ref = discharge capacity at this cycle index.
SOH_REFERENCE_CYCLE = 0

# --------------------------------------------------------------------------- #
# EOL
# --------------------------------------------------------------------------- #
EOL_SOH = 0.80

# --------------------------------------------------------------------------- #
# Knee detection (curvature method)
# --------------------------------------------------------------------------- #
# Minimum number of capacity observations for curvature-based detection.
MIN_POINTS = 20

SPLINE_K = 3

# Smoothing is adaptive: the noise level sigma is estimated robustly (MAD of the
# cycle-to-cycle SOH differences), and the smoothing spline factor is
# ``s = MULTIPLIER * (n - sqrt(2n)) * sigma^2``.  The primary and the sweep
# multipliers are fractions of the total sum of squares ``sum((y-mean)^2)``.
SMOOTH_PRIMARY_MULT = 10.0
SMOOTH_SWEEP_MULTS = [3.0, 10.0, 30.0]

# Number of points on the dense grid for evaluating the smooth curve.
GRID_POINTS = 600

# Coordinate scaling rule (dimensionless, identical for every cell):
#   x_scaled = (x - x_min) / (x_max - x_min)   (x = cycle number)
#   y_scaled = SOH                            (already dimensionless)
# Curvature kappa = |y''| / (1 + y'^2)^(3/2) is computed w.r.t. x_scaled and the
# knee position is mapped back to the real cycle number.
X_SCALE = "minmax"
Y_SCALE = "identity"

# Fraction of the x-range excluded at both edges (boundary artefacts).
EDGE_FRACTION = 0.05

# Fraction of the x-range excluded at the *beginning* of life.  The knee point
# is a late-life acceleration phenomenon; the initial rapid capacity fade
# (formation / SEI growth) creates a large curvature peak that is NOT a knee,
# so the first EARLY_FADE_FRACTION of the cycle range is excluded.
EARLY_FADE_FRACTION = 0.15

# Require the candidate knee to correspond to accelerating degradation
# (second derivative < 0 for a decreasing SOH curve).
REQUIRE_ACCELERATION = True

# If the 2nd-highest curvature peak >= this fraction of the highest peak, the
# knee is flagged AMBIGUOUS_KNEE.
AMBIGUITY_RATIO = 0.8

# --------------------------------------------------------------------------- #
# Reliability / sensitivity thresholds
# --------------------------------------------------------------------------- #
# Knee position is "stable" if the spread (max-min in cycles) across the
# smoothing sweep is <= this fraction of the observed cycle range.
STABLE_TOL_FRACTION = 0.10

# Minimum total SOH drop (1 - min SOH) for a knee to be physically meaningful.
MIN_SOH_DROP = 0.05

# Robustness gate: knee retained only if detected in >= this fraction of the
# smoothing settings.
DETECT_FRAC_MIN = 0.5

# Acceleration gate: a knee is only genuine if the smoothed late-life fade slope
# is at least this multiple of the early/mid-life slope (sustained acceleration).
# This distinguishes a real knee from linear or early-fade-dominated curves.
ACCEL_RATIO_THRESHOLD = 1.3

# --------------------------------------------------------------------------- #
# Bacon-Watts comparison method
# --------------------------------------------------------------------------- #
# Two methods agree if |curvature_knee - bacon_watts_knee| <= this fraction of
# the cycle range.
BW_AGREEMENT_TOL_FRACTION = 0.10

# --------------------------------------------------------------------------- #
# File paths (relative to the project root / output dir)
# --------------------------------------------------------------------------- #
DEFAULT_OUTPUT_DIR = "results/zhang2020"
FIGURES_SUBDIR = "figures"
KNEE_FIG_SUBDIR = "figures/knee_points"

CAPACITY_LONG_FILE = "capacity_long.csv"
KNEE_POINTS_FILE = "knee_points.csv"
KNEE_SUMMARY_FILE = "knee_detection_summary.csv"
EIS_METADATA_FILE = "eis_knee_metadata.csv"

ALL_DEGRADATION_FIGURE = "all_cells_degradation.png"
ALL_KNEE_SUMMARY_FIGURE = "all_cells_knee_summary.png"
CURVATURE_FIGURE = "curvature_vs_cycle.png"

FIGURE_DPI = 300

# Column order for the final knee_points.csv.
KNEE_POINTS_COLUMNS = [
    "dataset",
    "cell_id",
    "aging_temperature",
    "n_capacity_observations",
    "max_cycle",
    "min_soh",
    "knee_cycle",
    "knee_soh",
    "knee_curvature",
    "knee_status",
    "knee_reliability",
    "knee_cycle_comparison",
    "method_agreement",
    "eol_cycle",
    "eol_soh",
    "eol_status",
    "knee_eol_relation",
    "detection_method",
    "notes",
]
