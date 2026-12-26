"""Dataset registry for the unified multi-dataset EIS preprocessing pipeline.

Maps the five dataset IDs (``stanford``, ``zhang2020``, ``denso``, ``niri``,
``kit``) to their local ``data_root`` paths and the loader entry points.

All paths below were verified against the actual local filesystem during the
dataset inventory scan (see ``processed/dataset_inventory.csv``).
"""

from __future__ import annotations

# --------------------------------------------------------------------------- #
# Dataset registry (verified local paths)
# --------------------------------------------------------------------------- #
DATASETS = {
    "stanford": {
        "data_root": r"raw_datasets\Stanford",
        "loader": "stanford",
        "description": "Stanford 22-cell multi-SOC EIS aging dataset (Khan, Chu, Onori)",
    },
    "zhang2020": {
        "data_root": r"raw_datasets\Zhang2020",
        "loader": "zhang2020",
        "description": "Zhang 2020 Nature Comm. degradation-pattern EIS dataset",
    },
    "denso": {
        "data_root": r"raw_datasets\Denso",
        "loader": "denso",
        "description": "NREL/DENSO aging study (Gasper et al.), preprocessed data.csv",
    },
    "niri": {
        "data_root": r"raw_datasets\NiriWarwick",
        "loader": "niri",
        "description": "Niri/Warwick Data-in-Brief (Rashid 2023), DIB_Data.zip (.xls + .csv)",
    },
    "kit": {
        "data_root": r"raw_datasets\KIT_228_cell",
        "loader": "kit",
        "description": "KIT 228-cell dataset (Luh & Blank) - 10.35097-1969.tar present",
        "status": "READY",
    },
}

# --------------------------------------------------------------------------- #
# Unified long-format schema
# --------------------------------------------------------------------------- #
# Columns that every loader must return (missing values -> NaN).
UNIFIED_COLUMNS = [
    "dataset",
    "cell_id",
    "spectrum_id",
    "cycle_number",
    "aging_day",
    "soc",
    "eis_temperature",
    "aging_temperature",
    "frequency",
    "Z_re",
    "Z_im",
    "capacity_Ah",
    "SOH_official",
    "soh_basis",
    "source_file",
]

# Metadata columns kept at the top of the feature table (non-feature).
FEATURE_META_COLUMNS = [
    "dataset",
    "cell_id",
    "spectrum_id",
    "cycle_number",
    "aging_day",
    "soc",
    "eis_temperature",
    "aging_temperature",
    "capacity_Ah",
    "SOH_calculated",
    "SOH_official",
    "soh_basis",
    "source_file",
]
