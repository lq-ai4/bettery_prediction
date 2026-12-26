"""Feature-extraction modules for the Stanford 22-cell EIS pipeline.

Public API (each takes a single-spectrum DataFrame ``df_spectrum`` with columns
``freq, Z_re, Z_im`` and returns a flat dict of prefixed features):

    extract_statistical_features
    extract_nyquist_features
    extract_band_features
    extract_fixed_frequency_features
    extract_ecm_features
"""

from __future__ import annotations

import pandas as pd

from .statistical import extract_statistical_features
from .nyquist import extract_nyquist_features
from .frequency_band import extract_band_features
from .fixed_frequency import extract_fixed_frequency_features
from .ecm import extract_ecm_features, fit_randles_l, fit_two_arc_l

__all__ = [
    "extract_statistical_features",
    "extract_nyquist_features",
    "extract_band_features",
    "extract_fixed_frequency_features",
    "extract_ecm_features",
    "fit_randles_l",
    "fit_two_arc_l",
    "build_feature_groups",
]

# The direct (non-ECM) feature extractors, in call order.
DIRECT_EXTRACTORS = [
    extract_statistical_features,
    extract_nyquist_features,
    extract_band_features,
    extract_fixed_frequency_features,
]


def build_feature_groups(df_features: pd.DataFrame) -> dict[str, list[str]]:
    """Return ``FEATURE_GROUPS`` mapping group name -> list of columns.

    Groups are determined by column-name prefix so downstream code can compare
    "ECM only", "statistical only", "fixed frequency only", "full feature", etc.
    """
    return {
        "ecm": [c for c in df_features.columns if c.startswith("ecm_")],
        "statistical": [c for c in df_features.columns if c.startswith("stat_")],
        "nyquist": [c for c in df_features.columns if c.startswith("nyq_")],
        "frequency_band": [c for c in df_features.columns if c.startswith("band_")],
        "fixed_frequency": [c for c in df_features.columns if c.startswith("f_")],
        "qc": [c for c in df_features.columns if c.startswith("qc_")],
    }
