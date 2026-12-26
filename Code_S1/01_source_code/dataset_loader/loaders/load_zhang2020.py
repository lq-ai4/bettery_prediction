"""Loader for Zhang et al. (2020), Nature Communications 11, 1706.

Reads ``Capacity data.zip`` and ``EIS data.zip`` directly (no manual
extraction) and returns the unified long format.

Verified data structure
-----------------------
* ``Capacity data.zip`` -> 12 ``Data_Capacity_{T}C{NN}.txt`` files (two raw
  column layouts, 4 or 6 columns).  ``ox/red == 0`` is the discharge half-cycle;
  discharge capacity per cycle = ``max(Capacity/mA.h)`` over that half-cycle.
* ``EIS data.zip`` -> 88 ``EIS_state_{I..IX}_{T}C{NN}.txt`` files (13 cells).
  Columns (header present in some files): ``time/s, cycle number, freq/Hz,
  Re(Z)/Ohm, -Im(Z)/Ohm, |Z|/Ohm, Phase/deg``.

Sign conventions
----------------
* The file stores ``-Im(Z)`` (the negated imaginary part); we flip the sign to
  obtain the physical ``Im(Z)``.
* ``cycle number`` in the EIS files is 1-indexed while the capacity files are
  0-indexed, so ``capacity_cycle = eis_cycle - 1`` (verified on 45C02, where
  capacity spans 0..309 and EIS spans 1..310).  This offset is recorded here and
  the raw ``eis_cycle`` is preserved in ``cycle_number``.

SOH
---
``SOH = Q_discharge(n) / Q_discharge(cycle 0)`` (cell's own initial discharge
capacity), consistent with ``zhang2020_knee.py``.
"""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

logger = __import__("logging").getLogger(__name__)

_STATE_RE = re.compile(r"state_([IVX]+)_", re.IGNORECASE)
_TEMP_CELL_RE = re.compile(r"_(\d+)C(\d{2})\.txt$", re.IGNORECASE)


def _find_zips(data_root: Path) -> tuple[Path, Path]:
    cap_zip = data_root / "Capacity data.zip"
    eis_zip = data_root / "EIS data.zip"
    if not (cap_zip.exists() and eis_zip.exists()):
        raise FileNotFoundError(
            f"Zhang2020 ZIPs not found under {data_root}. "
            f"Expected 'Capacity data.zip' and 'EIS data.zip'."
        )
    return cap_zip, eis_zip


def _parse_capacity_zip(cap_zip: Path) -> dict[str, pd.Series]:
    """Return {cell_id: Series[cycle_number -> discharge_capacity_Ah]}."""
    zf = zipfile.ZipFile(cap_zip)
    out: dict[str, pd.Series] = {}
    for name in zf.namelist():
        if not name.endswith(".txt") or "Data_Capacity" not in name or "__MACOSX" in name:
            continue
        m = _TEMP_CELL_RE.search(name)
        if not m:
            continue
        cell = f"{int(m.group(1))}C{int(m.group(2)):02d}"
        raw = zf.read(name).decode("latin-1")
        df = pd.read_csv(io.StringIO(raw), sep="\t", skiprows=1, header=None, engine="python")
        ncol = df.shape[1]
        col_cycle, col_ox, col_cap = 1, 2, (3 if ncol == 4 else 5)
        df = df.iloc[:, [col_cycle, col_ox, col_cap]]
        df.columns = ["cycle_number", "ox_red", "capacity_mAh"]
        df = df.apply(pd.to_numeric, errors="coerce")
        discharge = df[df["ox_red"] == 0]
        per_cycle = discharge.groupby("cycle_number")["capacity_mAh"].max() / 1000.0  # Ah
        out[cell] = per_cycle
    return out


def _parse_eis_zip(eis_zip: Path, capacity: dict[str, pd.Series]) -> pd.DataFrame:
    zf = zipfile.ZipFile(eis_zip)
    frames = []
    for name in zf.namelist():
        if not name.endswith(".txt") or "EIS_state" not in name or "__MACOSX" in name:
            continue
        m = _TEMP_CELL_RE.search(name)
        if not m:
            continue
        temp = int(m.group(1))
        cell = f"{temp}C{int(m.group(2)):02d}"
        st = _STATE_RE.search(name)
        state = st.group(1) if st else None

        raw = zf.read(name).decode("latin-1")
        lines = raw.splitlines()
        # some files have a header line; detect and skip it
        first = lines[0].strip()
        if first and not re.match(r"^[-+]?\d", first.split("\t")[0].strip()):
            lines = lines[1:]
        text = "\n".join(lines)
        df = pd.read_csv(io.StringIO(text), sep="\t", header=None, engine="python")
        df = df.iloc[:, [1, 2, 3, 4]]
        df.columns = ["cycle_number", "frequency", "Z_re", "Z_im_raw"]
        df = df.apply(pd.to_numeric, errors="coerce")
        df["Z_im"] = -df["Z_im_raw"]  # file stores -Im(Z)
        df = df.drop(columns=["Z_im_raw"])

        cap = capacity.get(cell)
        # SOH via capacity (1-indexed EIS -> 0-indexed capacity: -1 offset)
        if cap is not None and len(cap):
            ref = float(cap.iloc[0])
            cap_cycle = df["cycle_number"] - 1
            cap_ah = cap_cycle.map(cap)
            soh = cap_ah / ref if ref > 0 else np.nan
        else:
            cap_ah = np.nan
            soh = np.nan

        df["cell_id"] = cell
        df["spectrum_id"] = [f"{cell}_state{state}_c{int(c)}" for c in df["cycle_number"]]
        df["soc"] = np.nan
        df["eis_temperature"] = float(temp)
        df["aging_temperature"] = float(temp)
        df["aging_day"] = np.nan
        df["capacity_Ah"] = cap_ah
        df["SOH_calculated"] = soh
        df["SOH_official"] = np.nan
        df["soh_basis"] = "discharge_capacity/initial"
        df["source_file"] = Path(name).name
        df["state"] = state
        frames.append(df[["cell_id", "spectrum_id", "cycle_number", "soc",
                          "eis_temperature", "aging_temperature", "aging_day",
                          "frequency", "Z_re", "Z_im", "capacity_Ah",
                          "SOH_calculated", "SOH_official", "soh_basis", "source_file"]])

    if not frames:
        raise FileNotFoundError(f"No Zhang2020 EIS files parsed from {eis_zip}")
    return pd.concat(frames, ignore_index=True)


def load_zhang2020(data_root: str | Path) -> pd.DataFrame:
    root = Path(data_root)
    cap_zip, eis_zip = _find_zips(root)
    logger.info("Zhang2020: parsing %s + %s", cap_zip.name, eis_zip.name)
    capacity = _parse_capacity_zip(cap_zip)
    df = _parse_eis_zip(eis_zip, capacity)
    df["dataset"] = "zhang2020"
    return df
