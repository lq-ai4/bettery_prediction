"""Loader for the NREL/DENSO aging study (Gasper et al.).

Reads the pre-processed ``data.csv`` (wide format) shipped in the
``battery_capacity_from_eis`` repository, which is a CSV export of the DENSO
aging-study EIS measurements.  The original ``.mat`` files in the same folder are
MATLAB v7.3 ``table`` objects that ``scipy`` cannot read directly, so this loader
uses the CSV export instead (no MATLAB required).

Verified data structure (``data.csv``)
--------------------------------------
* one row per EIS measurement (467 rows), wide format.
* ``seriesIdx``   -> cell id (31 cells)
* ``q``           -> relative capacity / SOH (fraction, ~0.65 .. 1.0)
* ``TdegC_EIS``   -> EIS measurement temperature (degC: -10, 0, 10, 25)
* ``soc_EIS``     -> SOC (fraction: 0.1, 0.3, 0.5, 0.7, 0.9)
* ``Zreal_{f}Hz`` / ``Zimag_{f}Hz`` -> impedance real / imag (Ohm), 87 frequencies
  from 3.2e4 Hz down to 0.005 Hz.

Capacity / SOH
--------------
``data.csv`` provides **only** the relative capacity ``q`` (SOH), not an absolute
Ah capacity.  Therefore ``capacity_Ah`` is NaN and ``SOH_official = q`` with
``soh_basis = "relative_capacity_q"``.  Impedance is in Ohms (high-power cells,
mOhm-range magnitude), not normalized.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

logger = __import__("logging").getLogger(__name__)

_FREQ_RE = re.compile(r"^Zreal_(.+?)Hz$", re.IGNORECASE)


def _find_data_csv(data_root: Path) -> Path:
    p = data_root / "data.csv"
    if p.exists():
        return p
    candidates = list(data_root.rglob("data.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"Denso data.csv not found under {data_root}. "
            "The original .mat files are MATLAB v7.3 tables and cannot be read by scipy."
        )
    return candidates[0]


def _parse_freq(col: str) -> float | None:
    m = _FREQ_RE.match(col)
    if not m:
        return None
    return float(m.group(1).replace("+", "").replace("e", "e", 1))


def load_denso(data_root: str | Path) -> pd.DataFrame:
    root = Path(data_root)
    csv_path = _find_data_csv(root)
    logger.info("Denso: parsing %s", csv_path)

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    zre_cols = [c for c in df.columns if c.startswith("Zreal_")]
    zim_cols = [c for c in df.columns if c.startswith("Zimag_")]
    if not zre_cols:
        raise ValueError(f"Denso data.csv has no Zreal_* columns. Found: {list(df.columns)}")

    freq_map = {c: _parse_freq(c) for c in zre_cols}

    long_parts = []
    for i, row in df.iterrows():
        cell = f"d{int(row['seriesIdx']):02d}"
        q = float(row["q"]) if pd.notna(row["q"]) else np.nan
        soc_frac = float(row["soc_EIS"]) if pd.notna(row["soc_EIS"]) else np.nan
        temp = float(row["TdegC_EIS"]) if pd.notna(row["TdegC_EIS"]) else np.nan

        freqs = [freq_map[c] for c in zre_cols]
        zre = [float(row[c]) if pd.notna(row[c]) else np.nan for c in zre_cols]
        zim = [float(row[c]) if pd.notna(row[c]) else np.nan for c in zim_cols]

        sid = f"{cell}_e{i:04d}"
        sub = pd.DataFrame({
            "cell_id": [cell] * len(freqs),
            "spectrum_id": [sid] * len(freqs),
            "cycle_number": [np.nan] * len(freqs),
            "soc": [soc_frac * 100.0] * len(freqs),
            "eis_temperature": [temp] * len(freqs),
            "aging_temperature": [np.nan] * len(freqs),
            "aging_day": [np.nan] * len(freqs),
            "frequency": freqs,
            "Z_re": zre,
            "Z_im": zim,
            "capacity_Ah": [np.nan] * len(freqs),
            "SOH_calculated": [np.nan] * len(freqs),
            "SOH_official": [q] * len(freqs),
            "soh_basis": ["relative_capacity_q"] * len(freqs),
            "source_file": [csv_path.name] * len(freqs),
        })
        long_parts.append(sub)

    out = pd.concat(long_parts, ignore_index=True)
    out["dataset"] = "denso"
    return out
