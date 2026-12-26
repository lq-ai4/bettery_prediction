"""Loader for Niri et al. (2023), Faraji-Niri et al., J. Energy Storage 58, 106295.

Source
------
PMC:  https://pmc.ncbi.nlm.nih.gov/articles/PMC10293954/
DOI:  10.1016/j.est.2022.106295
Mirrored in the DENSO repo: ``data/Faraji-Niri_2023/WholeDataRealSOH.mat``.

Original file
-------------
``WholeDataRealSOH.mat`` -- a MATLAB **table** ``WholeDataRealSOH`` with columns:
    ``Cell_Name``  (cell array) -> cell id
    ``SoH_Actual`` (cell array) -> actual state-of-health (scaled)
    ``Temp``       (cell array) -> temperature (degC)
    ``SoC``        (cell array) -> state of charge
    ``EIS``        (cell array of Nx3 matrices: [freq, Z_real, Z_imag])

.. note::
    ``scipy.io.loadmat`` cannot read MATLAB ``table`` objects.  Convert once::

        load('WholeDataRealSOH.mat');
        save('WholeDataRealSOH_struct.mat', '-struct', 'WholeDataRealSOH');

    and pass the resulting ``_struct.mat`` to this loader.

Field mapping / units
---------------------
* ``EIS[:,0]``  -> ``freq`` (Hz)
* ``EIS[:,1]``  -> ``Z_re`` (Ohm; unit not restated in source, kept as-is)
* ``EIS[:,2]``  -> ``Z_im`` (Ohm; sign convention recorded from source as-is)
* ``SoH_Actual`` -> ``soh`` (fraction).  The reference MATLAB loader computes
                    ``q = SoH_Actual / 10000``, i.e. ``SoH_Actual`` is stored
                    scaled by 1e4.  We follow the reference (divide by 1e4) and
                    also keep the raw value in ``soh_raw``.
* ``Temp``      -> ``temperature`` (degC)
* ``SoC``       -> ``soc`` (unit not restated in source; kept as-is)

Capacity
--------
The Niri dataset provides **SOH** (relative capacity) but **no absolute
capacity in Ah**.  Therefore ``capacity`` is set to ``"/"`` (capacity
unavailable in original dataset) and the SOH label is exposed in ``soh``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .. import common

logger = logging.getLogger(__name__)

_FILE_CANDIDATES = [
    "WholeDataRealSOH_struct.mat",
    "WholeDataRealSOH.mat",
    "WholeDataRealSOH_v73.mat",
]


def _unwrap_cell(v) -> list:
    """Flatten a MATLAB cell array (which scipy returns as object ndarray)."""
    v = np.asarray(v, dtype=object).reshape(-1)
    out = []
    for x in v:
        if isinstance(x, np.ndarray) and x.size == 1:
            x = x.item()
        out.append(x)
    return out


def _load_struct(mat_path: Path) -> dict:
    mat = common.read_mat(mat_path)
    out: dict = {}
    for key, val in mat.items():
        if key.startswith("__"):
            continue
        out[key] = val
    return out


def load_niri2023(data_root: str | Path) -> pd.DataFrame:
    """Load the Niri2023 EIS + SOH data into the unified long format."""
    root = Path(data_root)
    mat_path = None
    for cand in _FILE_CANDIDATES:
        p = root / cand
        if p.exists():
            mat_path = p
            break
    if mat_path is None:
        raise FileNotFoundError(
            "Niri WholeDataRealSOH.mat not found under data_root.\n"
            "Convert with:\n"
            "    load('WholeDataRealSOH.mat'); save('WholeDataRealSOH_struct.mat','-struct','WholeDataRealSOH');\n"
            f"Please check data_root: {root}"
        )

    logger.info("Loading Niri2023 from %s", mat_path)
    mat = _load_struct(mat_path)

    required = {"Cell_Name", "SoH_Actual", "Temp", "SoC", "EIS"}
    missing = required - set(mat)
    if missing:
        raise common.DataFormatError(
            f"Niri .mat missing fields {sorted(missing)}. Available: {sorted(mat)}"
        )

    cell_names = _unwrap_cell(mat["Cell_Name"])
    soh_raw = _unwrap_cell(mat["SoH_Actual"])
    temps = _unwrap_cell(mat["Temp"])
    socs = _unwrap_cell(mat["SoC"])
    eis_cells = _unwrap_cell(mat["EIS"])

    n = len(eis_cells)
    frames = []
    for i in range(n):
        eis = np.asarray(eis_cells[i], dtype=float)
        if eis.ndim != 2 or eis.shape[1] < 3:
            raise common.DataFormatError(f"Niri EIS[{i}] has unexpected shape {eis.shape}")
        sub = pd.DataFrame(
            {
                "freq": eis[:, 0],
                "Z_re": eis[:, 1],
                "Z_im": eis[:, 2],
            }
        )
        sub["cell_id"] = cell_names[i]
        sub["temperature"] = float(temps[i])
        sub["soc"] = float(socs[i])
        # Reference loader: SOH = SoH_Actual / 10000 (scaled by 1e4).
        sub["soh"] = float(soh_raw[i]) / 10000.0
        sub["soh_raw"] = float(soh_raw[i])
        sub["cycle"] = np.nan
        sub["capacity"] = common.MISSING  # capacity unavailable in original dataset
        frames.append(sub)

    df = pd.concat(frames, ignore_index=True)
    df = common.finalize(df, "niri2023", extra_columns=["soh", "soh_raw"])
    return df
