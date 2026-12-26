"""Configuration for Stage 4A: Zhang2020 feature-optimization experiments.

Stage 4A trains GPR / XGBoost / LightGBM on the fixed state-I measurement of
Zhang2020 under four feature schemes (B0 original OOF, B1 raw 96 features,
B2 raw + initial-delta, B3 raw + delta + relative), reuses the Stage-2 knee
detection, and compares SOH prediction + KP identification.  No hyper-parameter
search, no deep models, no figures.
"""

from __future__ import annotations

TARGET_CELLS = ["25C01", "25C05", "25C07"]
CONTROL_CELLS = ["25C02", "25C03", "25C08", "35C01", "35C02", "45C01", "45C02"]
MODELS = ["GPR", "XGBoost", "LightGBM"]

STATE = "I"
EIS_TO_CAPACITY_OFFSET = 1
EOL_SOH = 0.80

RANDOM_STATE = 42
GPR_MAX_TRAIN_POINTS = 1500

FEATURE_PREFIXES = ("stat_", "nyq_", "band_")
LABEL = "SOH_calculated"  # Zhang feature table uses SOH_calculated (no target_soh)

# relative-feature denominator protection
REL_DENOM_MIN = 1e-6

# Input files (mojibake names resolved by glob).
import glob as _g
EIS_FEATURES_FILE = _g.glob("processed/zhang2020/eis_features*.csv")[0]
BASELINE_PREDICTIONS_FILE = "results/multidataset_baseline/baseline_predictions.csv"

DEFAULT_OUTPUT_DIR = "eis_model_optimization/stage4A_zhang"
