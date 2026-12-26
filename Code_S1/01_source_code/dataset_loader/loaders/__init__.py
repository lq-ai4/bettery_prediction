"""Dataset-specific loaders for the unified multi-dataset EIS pipeline.

Each loader takes ``data_root`` and returns a unified long-format DataFrame
(see ``dataset_config.UNIFIED_COLUMNS``): one row per (spectrum, frequency)
with ``frequency, Z_re, Z_im`` and metadata / SOH labels.

Dataset IDs (used by ``preprocess.py --dataset``):

    stanford   -> load_stanford
    zhang2020  -> load_zhang2020
    denso      -> load_denso
    niri       -> load_niri
    kit        -> load_kit
"""

from .load_denso import load_denso
from .load_zhang2020 import load_zhang2020
from .load_stanford import load_stanford
from .load_niri import load_niri
from .load_kit import load_kit

LOADERS = {
    "stanford": load_stanford,
    "zhang2020": load_zhang2020,
    "denso": load_denso,
    "niri": load_niri,
    "kit": load_kit,
}

__all__ = [
    "load_stanford",
    "load_zhang2020",
    "load_denso",
    "load_niri",
    "load_kit",
    "LOADERS",
]
