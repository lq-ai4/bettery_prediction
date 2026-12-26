"""Battery EIS dataset loaders -> unified long-format pandas DataFrames.

Each loader returns a DataFrame whose columns are a superset of::

    dataset, cell_id, cycle, soc, temperature, freq, Z_re, Z_im, capacity

with ``freq`` (Hz), ``Z_re`` / ``Z_im`` (Ohm), ``capacity`` (Ah) as the core
fields.  The string ``"/"`` marks fields that are absent from the source
dataset entirely (never a proxy for "not implemented").
"""

from . import common
from .loaders import (
    LOADERS,
    load_buchicchio2023,
    load_denso,
    load_kit228,
    load_niri2023,
    load_stanford,
    load_zhang2020,
)

__all__ = [
    "common",
    "LOADERS",
    "load_denso",
    "load_zhang2020",
    "load_niri2023",
    "load_buchicchio2023",
    "load_stanford",
    "load_kit228",
    "load_all_datasets",
    "concatenate_datasets",
    "build_summary",
]


def load_all_datasets(data_roots: dict[str, str]) -> dict[str, "pandas.DataFrame"]:
    """Load every dataset from the given ``data_root`` mapping.

    Parameters
    ----------
    data_roots:
        Mapping ``{dataset_key: data_root_directory}``.  Keys are ``denso``,
        ``zhang2020``, ``niri2023``, ``buchicchio2023``, ``stanford``,
        ``kit228``.

    Returns
    -------
    dict of ``{key: DataFrame}``.
    """
    import pandas as pd

    out: dict[str, pd.DataFrame] = {}
    for key, root in data_roots.items():
        if key not in LOADERS:
            raise KeyError(f"Unknown dataset key {key!r}. Known: {list(LOADERS)}")
        out[key] = LOADERS[key](root)
    return out


def concatenate_datasets(dfs: dict[str, "pandas.DataFrame"]) -> "pandas.DataFrame":
    """Concatenate all datasets into a single long-format DataFrame."""
    import pandas as pd

    from .common import STANDARD_COLUMNS

    df_all = pd.concat(list(dfs.values()), ignore_index=True, sort=False)
    ordered = [c for c in STANDARD_COLUMNS if c in df_all.columns]
    ordered += [c for c in df_all.columns if c not in ordered]
    return df_all[ordered]


def build_summary(dfs: dict[str, "pandas.DataFrame"]) -> "pandas.DataFrame":
    """Return the cross-dataset summary table."""
    return common.build_summary(dfs)
