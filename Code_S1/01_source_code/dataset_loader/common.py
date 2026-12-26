"""Shared utilities for the battery EIS dataset loaders.

This module defines:
  * the unified output schema (core + metadata columns),
  * the "/" sentinel used when a field is *entirely absent* from a source,
  * generic readers for CSV / TXT / XLSX / MAT files,
  * magnitude+phase -> real/imag conversion (with phase-unit detection),
  * wide (one-column-per-frequency) -> long format expansion,
  * data-quality reporting and summary helpers.

All loaders are expected to return a pandas DataFrame whose columns are a
superset of :data:`CORE_COLUMNS` and :data:`META_COLUMNS`.

Conventions
-----------
* ``freq``        : Hz (float)
* ``Z_re`` / ``Z_im`` : Ohm (float).  Sign convention follows the source and is
                        documented per-loader.  No silent sign flips.
* ``capacity``    : Ah (float)
* ``MISSING`` (``"/"``) : used *only* when the source has no such information at
                        all.  Missing *records* are left as ``NaN``.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #
MISSING = "/"

CORE_COLUMNS = ["freq", "Z_re", "Z_im", "capacity"]
META_COLUMNS = ["dataset", "cell_id", "cycle", "soc", "temperature"]
STANDARD_COLUMNS = META_COLUMNS + CORE_COLUMNS

# Extra columns that individual loaders may add (preserved on concatenation).
EXTRA_COLUMNS = [
    "soh",            # state-of-health (fraction or %, source-dependent)
    "state",          # Zhang2020 EIS "state" label (I..IX)
    "days",           # Stanford aging days
    "timestamp",
    "age_type",       # KIT
    "sequence",       # KIT checkup / sequence number
]

_TABLE_OPAQUE_CLASS = b"table"


class DataFormatError(RuntimeError):
    """Raised when a file cannot be parsed (e.g. a MATLAB table)."""


# --------------------------------------------------------------------------- #
# Generic file discovery / reading
# --------------------------------------------------------------------------- #
def find_files(
    root: Path,
    patterns: Iterable[str],
    required: bool = True,
) -> list[Path]:
    """Return files under *root* matching any glob pattern (case-insensitive).

    Parameters
    ----------
    root:
        Directory to search (recursively).
    patterns:
        Globbing patterns, e.g. ``("*.csv", "*.txt")``.
    required:
        If ``True`` and nothing matches, raise ``FileNotFoundError``.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(
            f"data_root not found: {root}\n"
            "Please check data_root points to the correct directory."
        )
    found: list[Path] = []
    for pat in patterns:
        found.extend(root.rglob(pat))
    # de-duplicate while preserving order
    seen = set()
    out = []
    for f in found:
        key = str(f).lower()
        if key not in seen:
            seen.add(key)
            out.append(f)
    if required and not out:
        raise FileNotFoundError(
            f"No files matching {list(patterns)} found under {root}.\n"
            "Please check data_root ..."
        )
    return out


def _sniff_delimiter(text: str) -> str:
    for delim in ("\t", ",", ";"):
        if delim in text:
            return delim
    return "\t"


def read_delimited_auto(
    path: Path,
    header: int = 0,
    **kwargs,
) -> pd.DataFrame:
    """Read a delimited text file with automatic delimiter / encoding detection."""
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = raw.decode("latin-1")

    delim = _sniff_delimiter(text.split("\n")[0] if text else "")
    return pd.read_csv(path, sep=delim, header=header, **kwargs)


def read_mat(path: Path, **kwargs):
    """Load a ``.mat`` file, raising a clear error for MATLAB ``table`` objects.

    scipy.io.loadmat cannot decode MATLAB ``table`` objects (they are stored as
    opaque MCOS objects in v5 files).  If one is detected, we raise
    :class:`DataFormatError` with the exact MATLAB one-liner to convert it to a
    scipy-readable struct.
    """
    import scipy.io as sio

    mat = sio.loadmat(str(path), squeeze_me=True, struct_as_record=False, **kwargs)
    _reject_matlab_table(mat, path)
    return mat


def _reject_matlab_table(mat: dict, path: Path) -> None:
    from scipy.io.matlab import MatlabOpaque

    for name, value in mat.items():
        if name.startswith("__"):
            continue
        if isinstance(value, MatlabOpaque) or (
            hasattr(value, "dtype") and value.dtype.names is not None
        ):
            opaque = _get_opaque(value)
            if opaque is None:
                continue
            klass = _opaque_field(opaque, "s2")
            if klass == _TABLE_OPAQUE_CLASS:
                varname = _opaque_field(opaque, "s0") or b"<table>"
                raise DataFormatError(
                    f"{path} contains a MATLAB 'table' object ('{varname.decode(errors='replace')}'), "
                    "which scipy.io.loadmat cannot read.\n"
                    "Convert it to plain variables in MATLAB and re-run, e.g.:\n\n"
                    f"    load('{Path(path).name}');\n"
                    f"    save('{Path(path).stem}_struct.mat', '-struct', "
                    + varname.decode(errors="replace")
                    + ");\n\n"
                    "Then point the loader at the '_struct.mat' file."
                )


def _get_opaque(value):
    from scipy.io.matlab import MatlabOpaque

    if isinstance(value, MatlabOpaque):
        return value
    if hasattr(value, "dtype") and value.dtype.names is not None:
        for f in value.dtype.names:
            sub = value[f]
            if isinstance(sub, MatlabOpaque):
                return sub
    return None


def _opaque_field(opaque, field: str):
    try:
        return opaque[field][0]
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Numeric helpers
# --------------------------------------------------------------------------- #
def to_numeric(series: pd.Series) -> pd.Series:
    """Coerce a series to numeric, mapping ``"/"`` and other non-numerics to NaN."""
    return pd.to_numeric(series.replace(MISSING, np.nan), errors="coerce")


def parse_complex_re_im(text) -> tuple[float, float]:
    """Parse a complex number written as ``(Re+Imj)`` or ``Re+Imj`` -> (re, im).

    Handles common source quirks such as a negative imaginary part written as
    ``Re+-Imj`` (normalised to ``Re-Imj``).
    """
    if pd.isna(text):
        return np.nan, np.nan
    s = str(text).strip().strip("()").replace("i", "j").replace(" ", "")
    # normalise adjacent signs: "+-" -> "-", "--" -> "+"
    s = s.replace("+-", "-").replace("--", "+")
    # ensure the imaginary unit has an explicit coefficient ("j" -> "1j")
    s = re.sub(r"([^0-9.])j$", r"\g<1>1j", s)
    s = re.sub(r"([0-9.+\-eE])j", r"\1j", s)
    try:
        z = complex(s)
        return z.real, z.imag
    except Exception as exc:  # noqa: BLE001
        raise DataFormatError(f"Cannot parse complex impedance value: {text!r}") from exc


def detect_phase_unit(phase: Iterable[float]) -> str:
    """Return ``'deg'`` or ``'rad'`` by inspecting the value range.

    A phase column whose |values| exceed ~2*pi is almost certainly degrees;
    otherwise radian.  This is a heuristic documented in the loaders, not an
    arbitrary default.
    """
    arr = np.asarray(list(phase), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return "deg"
    if np.nanmax(np.abs(arr)) > 2 * np.pi:
        return "deg"
    return "rad"


def mag_phase_to_re_im(mag, phase, phase_unit: str) -> tuple[np.ndarray, np.ndarray]:
    """Convert magnitude + phase to real/imag.

    ``Z_re = |Z|*cos(phase)``, ``Z_im = |Z|*sin(phase)`` with phase expressed
    either in degrees or radians (see :func:`detect_phase_unit`).
    """
    mag = np.asarray(mag, dtype=float)
    ph = np.asarray(phase, dtype=float)
    if phase_unit == "deg":
        ph = np.deg2rad(ph)
    return mag * np.cos(ph), mag * np.sin(ph)


# --------------------------------------------------------------------------- #
# Wide -> long expansion
# --------------------------------------------------------------------------- #
_FREQ_RE = re.compile(r"(\d+(?:\.\d+)?(?:e[+\-]?\d+)?)hz", re.IGNORECASE)


def expand_wide_to_long(
    df: pd.DataFrame,
    freq_column: str = "freq",
    zre_prefix: str = "Zreal",
    zim_prefix: str = "Zimag",
    id_columns: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Convert a wide EIS table (one column per frequency) into long format.

    The wide table is expected to have columns named like ``Zreal_3.2e+04Hz``
    and ``Zimag_3.2e+04Hz``.  Frequencies are parsed from the column names and
    shared across every row (each row = one spectrum).

    Returns a long DataFrame with columns ``freq``, ``Z_re``, ``Z_im`` plus the
    requested ``id_columns``.
    """
    id_columns = id_columns or []
    zre_cols = [c for c in df.columns if c.startswith(zre_prefix)]
    zim_cols = [c for c in df.columns if c.startswith(zim_prefix)]

    freq_map = {}
    for c in zre_cols:
        m = _FREQ_RE.search(c)
        if not m:
            raise DataFormatError(f"Cannot parse frequency from column name: {c!r}")
        freq_map[c] = float(m.group(1))

    if not zre_cols or len(zre_cols) != len(zim_cols):
        raise DataFormatError(
            "Wide EIS table must contain matched Zreal_*/Zimag_* columns."
        )

    long_parts = []
    for c in zre_cols:
        f = freq_map[c]
        cim = c.replace(zre_prefix, zim_prefix, 1)
        if cim not in zim_cols:
            raise DataFormatError(f"Missing imaginary column for {c} (expected {cim})")
        sub = pd.DataFrame(
            {
                "freq": np.full(len(df), f, dtype=float),
                "Z_re": pd.to_numeric(df[c], errors="coerce"),
                "Z_im": pd.to_numeric(df[cim], errors="coerce"),
            }
        )
        for idc in id_columns:
            sub[idc] = df[idc].to_numpy()
        long_parts.append(sub)
    return pd.concat(long_parts, ignore_index=True)


# --------------------------------------------------------------------------- #
# Schema finalization
# --------------------------------------------------------------------------- #
def finalize(
    df: pd.DataFrame,
    dataset: str,
    extra_columns: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Ensure the standard column set exists and is ordered correctly.

    Missing metadata columns are filled with ``"/"``; missing numeric core
    columns are filled with ``"/"`` as well (the caller decides).  Extra columns
    are kept after the standard ones.
    """
    df = df.copy()
    df["dataset"] = dataset
    for col in STANDARD_COLUMNS:
        if col not in df.columns:
            df[col] = MISSING

    ordered = list(STANDARD_COLUMNS)
    for col in (extra_columns or []) + EXTRA_COLUMNS:
        if col in df.columns and col not in ordered:
            ordered.append(col)
    for col in df.columns:
        if col not in ordered:
            ordered.append(col)
    return df[ordered]


def mark_absent(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Fill a whole column with the ``"/"`` sentinel (source has no such data)."""
    df = df.copy()
    df[column] = MISSING
    return df


# --------------------------------------------------------------------------- #
# Quality report / summary
# --------------------------------------------------------------------------- #
def _num(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(dtype=float)
    return to_numeric(df[col])


def quality_report(df: pd.DataFrame, name: str) -> dict:
    """Print a per-dataset data-quality report and return it as a dict."""
    sep = "=" * 30
    print(f"\n{sep}\nDataset: {name}\n{sep}")
    print(f"Shape: {df.shape}")

    freq = _num(df, "freq")
    zre = _num(df, "Z_re")
    zim = _num(df, "Z_im")
    cap = _num(df, "capacity")

    cells = df["cell_id"].nunique(dropna=True) if "cell_id" in df.columns else 0
    print(f"Cells: {cells}")

    if freq.notna().any():
        print(f"Frequency range: {freq.min():.6g} - {freq.max():.6g} Hz")
    else:
        print("Frequency range: N/A")
    if cap.notna().any():
        print(f"Capacity range: {cap.min():.6g} - {cap.max():.6g} Ah")
    else:
        print("Capacity range: N/A (unavailable)")

    if "soc" in df.columns:
        soc = _num(df, "soc")
        if soc.notna().any():
            print(f"SOC: {sorted(set(round(float(x), 4) for x in soc.dropna()))[:8]} ...")
        else:
            print("SOC: N/A")
    if "temperature" in df.columns:
        t = _num(df, "temperature")
        if t.notna().any():
            print(f"Temperature: {sorted(set(round(float(x), 2) for x in t.dropna()))} degC")
        else:
            print("Temperature: N/A")

    for col in CORE_COLUMNS:
        print(f"Missing {col}: {_num(df, col).isna().sum()}")

    slash_counts = {col: int((df[col] == MISSING).sum()) for col in CORE_COLUMNS}
    print(f'"/" counts: {slash_counts}')

    dup_cols = ["cell_id", "freq"]
    if "cycle" in df.columns and df["cycle"].notna().any():
        dup_cols = ["cell_id", "cycle", "freq"]
    if "soc" in df.columns and _num(df, "soc").notna().any():
        dup_cols = dup_cols + ["soc"]
    if "temperature" in df.columns and _num(df, "temperature").notna().any():
        dup_cols = dup_cols + ["temperature"]
    dup_cols = [c for c in dup_cols if c in df.columns]
    print(f"Duplicate records (subset={dup_cols}): {int(df.duplicated(subset=dup_cols).sum())}")
    print(f"Negative freq count: {int((freq <= 0).sum())}")
    print(f"Negative capacity count: {int((cap < 0).sum())}")

    report = {
        "dataset": name,
        "shape": df.shape,
        "n_cells": cells,
        "freq_min": float(freq.min()) if freq.notna().any() else np.nan,
        "freq_max": float(freq.max()) if freq.notna().any() else np.nan,
        "Z_re_min": float(zre.min()) if zre.notna().any() else np.nan,
        "Z_re_max": float(zre.max()) if zre.notna().any() else np.nan,
        "Z_im_min": float(zim.min()) if zim.notna().any() else np.nan,
        "Z_im_max": float(zim.max()) if zim.notna().any() else np.nan,
        "capacity_min": float(cap.min()) if cap.notna().any() else np.nan,
        "capacity_max": float(cap.max()) if cap.notna().any() else np.nan,
    }
    for col in CORE_COLUMNS:
        report[f"missing_{col}"] = int(_num(df, col).isna().sum())
        report[f'slash_{col}'] = int((df[col] == MISSING).sum())
    return report


def build_summary(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build a summary DataFrame across all loaded datasets."""
    rows = []
    for name, df in dfs.items():
        freq = _num(df, "freq")
        cap = _num(df, "capacity")
        soc = _num(df, "soc") if "soc" in df.columns else pd.Series(dtype=float)
        temp = _num(df, "temperature") if "temperature" in df.columns else pd.Series(dtype=float)

        # number of spectra = unique (cell, spectrum identity) -> approximate with
        # unique cell_id (if no cycle) or unique (cell_id, cycle)
        if "cycle" in df.columns and _num(df, "cycle").notna().any():
            spec_key = df[["cell_id", "cycle"]].astype(str).agg("|".join, axis=1)
        else:
            spec_key = df["cell_id"].astype(str)
        n_spectra = int(spec_key.nunique()) if "cell_id" in df.columns else len(df)

        rows.append(
            {
                "dataset": name,
                "n_cells": int(df["cell_id"].nunique()) if "cell_id" in df.columns else 0,
                "n_spectra": n_spectra,
                "n_rows": len(df),
                "freq_min": float(freq.min()) if freq.notna().any() else np.nan,
                "freq_max": float(freq.max()) if freq.notna().any() else np.nan,
                "capacity_min": float(cap.min()) if cap.notna().any() else np.nan,
                "capacity_max": float(cap.max()) if cap.notna().any() else np.nan,
                "n_soc": int(soc.nunique(dropna=True)),
                "n_temperature": int(temp.nunique(dropna=True)),
                "capacity_available": bool(cap.notna().any()),
            }
        )
    return pd.DataFrame(rows)
