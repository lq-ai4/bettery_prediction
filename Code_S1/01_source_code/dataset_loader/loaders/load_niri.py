"""Loader for the Niri/Warwick Data-in-Brief dataset (Rashid et al. 2023).

Reads the nested archive ``DIB_Data.zip -> DIB_Data/DIB_Data.zip`` which contains
per-cell EIS ``.xls`` files and capacity-check ``.csv`` files.

Verified data structure
-----------------------
* EIS: 360 ``.xls`` files named ``Cell{NN}_{SOH}SOH_{T}degC_{SOC}SOC_{id}.xls``
  (24 cells).  Each file is a 3-column table with **no header**:
  ``[frequency (Hz), Z_re (Ohm), Z_im (Ohm)]``, ~60 frequency points.  The
  imaginary part is already the physical ``Im(Z)`` (negative at low frequency =
  capacitive, positive at high frequency = inductive) so no sign flip is applied.
* Capacity check: 237 ``.csv`` files ``Cell{NN}_{SOH}SOH_Capacity_Check_...csv``
  (time series with an ``AhAccu`` column).

SOH / capacity
--------------
The SOH state is encoded in the filename (``95SOH`` -> 0.95, etc.).  This is a
**nominal SOH group label**, not an exact per-measurement Ah capacity, so:
``SOH_official = filename_SOH / 100`` and ``soh_basis = "filename_SOH_state"``.
``capacity_Ah`` is left NaN (the absolute Ah is only available by parsing the
capacity-check time series, which is out of scope for this loader).
"""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xlrd

logger = __import__("logging").getLogger(__name__)

_FNAME_RE = re.compile(
    r"Cell(\d+)_(\d+)SOH_(-?\d+)degC_(\d+)SOC_(\d+)\.xls$", re.IGNORECASE
)


def _open_nested_zip(data_root: Path) -> zipfile.ZipFile:
    outer = data_root / "DIB_Data.zip"
    if not outer.exists():
        raise FileNotFoundError(f"Niri DIB_Data.zip not found under {data_root}")
    outer_zf = zipfile.ZipFile(outer)
    inner_name = "DIB_Data/DIB_Data.zip"
    if inner_name in outer_zf.namelist():
        inner_bytes = outer_zf.read(inner_name)
        return zipfile.ZipFile(io.BytesIO(inner_bytes))
    # fallback: if already extracted / flat
    return outer_zf


def load_niri(data_root: str | Path) -> pd.DataFrame:
    root = Path(data_root)
    zf = _open_nested_zip(root)

    eis_names = [n for n in zf.namelist() if "EIS_Test" in n and n.endswith(".xls")]
    if not eis_names:
        raise FileNotFoundError(f"No Niri EIS .xls files found under {data_root}")

    frames = []
    for name in eis_names:
        m = _FNAME_RE.search(Path(name).name)
        if not m:
            logger.warning("Unrecognized Niri EIS filename %s, skipping", name)
            continue
        cell = f"n{int(m.group(1)):02d}"
        soh = int(m.group(2)) / 100.0
        temp = int(m.group(3))
        soc = int(m.group(4))
        fname = Path(name).name

        book = xlrd.open_workbook(file_contents=zf.read(name))
        sh = book.sheet_by_index(0)
        freq, zre, zim = [], [], []
        for r in range(sh.nrows):
            v = [sh.cell_value(r, c) for c in range(sh.ncols)]
            if len(v) < 3 or not all(isinstance(x, (int, float)) for x in v[:3]):
                continue
            freq.append(float(v[0]))
            zre.append(float(v[1]))
            zim.append(float(v[2]))

        if not freq:
            continue
        sid = f"{cell}_{int(soh*100)}SOH_{temp}C_{soc}SOC"
        sub = pd.DataFrame({
            "cell_id": [cell] * len(freq),
            "spectrum_id": [sid] * len(freq),
            "cycle_number": [np.nan] * len(freq),
            "soc": [float(soc)] * len(freq),
            "eis_temperature": [float(temp)] * len(freq),
            "aging_temperature": [float(temp)] * len(freq),
            "aging_day": [np.nan] * len(freq),
            "frequency": freq,
            "Z_re": zre,
            "Z_im": zim,
            "capacity_Ah": [np.nan] * len(freq),
            "SOH_calculated": [np.nan] * len(freq),
            "SOH_official": [soh] * len(freq),
            "soh_basis": ["filename_SOH_state"] * len(freq),
            "source_file": [fname] * len(freq),
        })
        frames.append(sub)

    out = pd.concat(frames, ignore_index=True)
    out["dataset"] = "niri"
    return out
