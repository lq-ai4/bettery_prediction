"""Loader for the Stanford 22-cell multi-SOC EIS dataset (Khan, Chu, Onori).

Source
------
OSF: https://osf.io/j2sn4/
Title: "Calendar and cycle aging dataset for lithium-ion batteries with
        multi-SOC electrochemical impedance spectroscopy measurements"

Original files
--------------
``EIS_data/csv/csv.zip``
    per-measurement CSV files named::

        ACRS_t{TEMP}_S{SOC}_{DAYS}d_S{CELL}_convert.csv   (cells S5-S7)
        ACR_t{TEMP}_S{SOC}_{DAYS}d_S{CELL}_convert.csv    (other cells)

    columns: ``Frequency`` (Hz), ``ReZ`` (Ohm), ``ImZ`` (Ohm)
    TEMP in {-10, 0, 10, 25, 45}, SOC in {0,25,50,75,100},
    DAYS in {0,10,20,40,70,90}, CELL in S1..S24.

``Capacity_data/FCC by charge_discharge method.xlsx``
    sheets ``Charging capacity`` / ``Discharge capacity``, unit **Ah**.
    Layout: a ``Cycle days`` column (0,10,20,40,70,90) and one column per cell
    ``S1..S24``.  (A second "SOH" block is also present and ignored.)

Field mapping / units
---------------------
* ``Frequency`` -> ``freq`` (Hz)
* ``ReZ``       -> ``Z_re`` (Ohm)
* ``ImZ``       -> ``Z_im`` (Ohm; negative = capacitive, source convention)
* filename ``S{CELL}`` -> ``cell_id``
* filename ``{DAYS}d``  -> ``days`` (aging days) and ``cycle``
* filename ``S{SOC}``   -> ``soc`` (%)
* filename ``t{TEMP}``  -> ``temperature`` (degC)
* discharge capacity   -> ``capacity`` (Ah)
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .. import common

logger = logging.getLogger(__name__)

_FILENAME_RE = re.compile(
    r"^(ACRS|ACR)_t(-?\d+)_S(\d+)_(\d+)d_S(\d+)_convert\.csv$", re.IGNORECASE
)


def _parse_eis_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if not {"Frequency", "ReZ", "ImZ"}.issubset(df.columns):
        raise common.DataFormatError(
            f"Stanford EIS CSV {path.name} missing columns. Found: {list(df.columns)}"
        )
    out = pd.DataFrame(
        {
            "freq": common.to_numeric(df["Frequency"]),
            "Z_re": common.to_numeric(df["ReZ"]),
            "Z_im": common.to_numeric(df["ImZ"]),
        }
    )
    return out


def _read_fcc_capacity(root: Path) -> pd.DataFrame:
    """Read discharge capacity (Ah) as a long table: cell_id x days -> capacity."""
    fcc_files = common.find_files(
        root, ("*FCC*charge_discharge*.xlsx", "*FCC*.xlsx"), required=True
    )
    fcc = fcc_files[0]

    xl = pd.ExcelFile(fcc)
    sheet = "Discharge capacity" if "Discharge capacity" in xl.sheet_names else xl.sheet_names[0]

    raw = pd.read_excel(fcc, sheet_name=sheet, header=None)

    # Locate header row (contains "Cycle days") and the block of numeric days.
    header_idx = None
    for i in range(len(raw)):
        if any(str(v).strip().lower() == "cycle days" for v in raw.iloc[i].values):
            header_idx = i
            break
    if header_idx is None:
        raise common.DataFormatError(f"Could not find 'Cycle days' header in {fcc.name}")

    header = [str(v).strip() for v in raw.iloc[header_idx].values]
    cell_cols = [h for h in header if re.fullmatch(r"S\d+", h)]
    if not cell_cols:
        raise common.DataFormatError(f"No cell columns (S1..S24) found in {fcc.name}")

    rows = []
    for i in range(header_idx + 1, len(raw)):
        days = raw.iloc[i, 0]
        try:
            days = float(days)
        except (TypeError, ValueError):
            break  # reached NaN / SOH block
        for j, cell in enumerate(header):
            if cell in cell_cols:
                val = raw.iloc[i, j]
                try:
                    cap = float(val)
                except (TypeError, ValueError):
                    cap = np.nan
                rows.append({"days": days, "cell_id": cell, "capacity": cap})

    if not rows:
        raise common.DataFormatError(f"No capacity data parsed from {fcc.name}")
    return pd.DataFrame(rows)


def load_stanford2026(data_root: str | Path) -> pd.DataFrame:
    """Load the Stanford 22-cell multi-SOC EIS data into the unified long format."""
    root = Path(data_root)

    eis_root = root / "EIS_data" / "csv" / "csv"

    eis_files = common.find_files(eis_root, ("*_convert.csv",))
    eis_files = [f for f in eis_files if "__MACOSX" not in str(f)]

    capacity = _read_fcc_capacity(root)

    frames = []
    for ef in eis_files:
        m = _FILENAME_RE.match(ef.name)
        if not m:
            logger.warning("Unrecognized Stanford EIS filename: %s, skipping", ef.name)
            continue
        _, temp, soc, days, cell = m.groups()

        eis = _parse_eis_csv(ef)
        eis["cell_id"] = f"S{cell}"
        eis["temperature"] = float(temp)
        eis["soc"] = float(soc)
        eis["days"] = float(days)
        eis["cycle"] = float(days)  # aging days used as cycle/aging-stage proxy

        # match capacity by cell + days
        cell_cap = capacity[
            (capacity["cell_id"] == f"S{cell}") & (capacity["days"] == float(days))
        ]
        eis["capacity"] = float(cell_cap["capacity"].iloc[0]) if len(cell_cap) else np.nan

        frames.append(eis)

    if not frames:
        raise FileNotFoundError(
            f"No Stanford EIS CSV files parsed under {root}. Please check data_root ..."
        )

    df = pd.concat(frames, ignore_index=True)
    df = common.finalize(df, "stanford", extra_columns=["days"])
    return df


def _read_fcc_soh(root: Path) -> pd.DataFrame:
    """Read the official SOH block (fraction 0-1) from the FCC workbook."""
    fcc = root / "Capacity_data" / "FCC by charge_discharge method.xlsx"
    raw = pd.read_excel(fcc, sheet_name="Discharge capacity", header=None)

    header_rows = [i for i in range(len(raw))
                   if str(raw.iloc[i, 0]).strip().lower() == "cycle days"]
    if len(header_rows) < 2:
        return pd.DataFrame(columns=["days", "cell_id", "soh"])

    hdr = header_rows[1]  # second "Cycle days" block = SOH
    header = [str(raw.iloc[hdr, j]).strip() for j in range(raw.shape[1])]
    cell_cols = {j: h for j, h in enumerate(header) if h.startswith("S") and h[1:].isdigit()}
    rows = []
    for i in range(hdr + 1, len(raw)):
        day = raw.iloc[i, 0]
        if pd.isna(day):
            break
        try:
            days = float(day)
        except (TypeError, ValueError):
            break
        for j, cell in cell_cols.items():
            try:
                v = float(raw.iloc[i, j])
            except (TypeError, ValueError):
                v = np.nan
            rows.append({"days": days, "cell_id": cell, "soh": v})
    return pd.DataFrame(rows)


def load_stanford(data_root: str | Path) -> pd.DataFrame:
    """Load Stanford EIS into the unified long format (with capacity + SOH)."""
    from config import EXCLUDED_CELLS, SOH_REFERENCE_STAGE

    root = Path(data_root)
    df = load_stanford2026(root)  # columns include capacity (Ah), days, cycle, soc, temperature

    df = df[~df["cell_id"].isin(EXCLUDED_CELLS)].copy()

    soh_df = _read_fcc_soh(root)
    soh_lookup = {(r.cell_id, float(r.days)): float(r.soh)
                  for r in soh_df.dropna(subset=["soh"]).itertuples()}

    # reference capacity = discharge capacity at day 0
    cap = pd.to_numeric(df["capacity"], errors="coerce")
    ref_by_cell = {}
    for cell in df["cell_id"].unique():
        sub = df[(df["cell_id"] == cell) & (df["days"] == float(SOH_REFERENCE_STAGE))]
        if len(sub):
            ref_by_cell[cell] = float(pd.to_numeric(sub["capacity"], errors="coerce").iloc[0])

    soh_calc = []
    soh_off = []
    for _, r in df.iterrows():
        ref = ref_by_cell.get(r.cell_id, np.nan)
        c = pd.to_numeric(r.capacity, errors="coerce")
        soh_calc.append(float(c / ref) if (np.isfinite(c) and np.isfinite(ref) and ref != 0) else np.nan)
        soh_off.append(soh_lookup.get((r.cell_id, float(r.days)), np.nan))

    out = pd.DataFrame({
        "dataset": "stanford",
        "cell_id": df["cell_id"].to_numpy(),
        "spectrum_id": [
            f"{r.cell_id}_d{int(r.days) if float(r.days) == int(float(r.days)) else float(r.days)}"
            f"_soc{int(r.soc)}_T{int(r.temperature)}"
            for r in df.itertuples()
        ],
        "cycle_number": np.nan,
        "aging_day": pd.to_numeric(df["days"], errors="coerce").to_numpy(),
        "soc": pd.to_numeric(df["soc"], errors="coerce").to_numpy(),
        "eis_temperature": pd.to_numeric(df["temperature"], errors="coerce").to_numpy(),
        "aging_temperature": 25.0,
        "frequency": pd.to_numeric(df["freq"], errors="coerce").to_numpy(),
        "Z_re": pd.to_numeric(df["Z_re"], errors="coerce").to_numpy(),
        "Z_im": pd.to_numeric(df["Z_im"], errors="coerce").to_numpy(),
        "capacity_Ah": cap.to_numpy(),
        "SOH_official": np.asarray(soh_off),
        "soh_basis": "discharge_capacity/initial",
        "source_file": "stanford_eis_csv",
    })
    out["SOH_calculated"] = np.asarray(soh_calc)
    return out
