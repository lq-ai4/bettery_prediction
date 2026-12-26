"""Loader for the KIT 228-cell comprehensive aging dataset (Luh & Blank, 2024).

Source
------
RADAR4KIT (Karlsruhe Institute of Technology).
    Result data (v2):   DOI 10.35097/1969
    Original (v1):      DOI 10.35097/1947
    EIS addendum:       DOI 10.35097/krk531nmj4bsshha  (``cell_eisv2_fixed.zip``)
Paper:  Luh & Blank, "Comprehensive battery aging dataset: capacity and
        impedance fade measurements of a lithium-ion NMC/C-SiO cell",
        Scientific Data 11, 1004 (2024). DOI 10.1038/s41597-024-03831-x
Official Python reader: https://github.com/energystatusdata/bat-age-data-scripts/

Notes
-----
This loader is **auto-detecting** because the RADAR archive is login-gated and
the exact directory layout / file naming was not verifiable at the time of
writing.  The column names used below are taken verbatim from the official
``config_labels.py`` in the repository above (the authoritative source), so the
mapping is exact even if file names vary.

The result data consists of CSV files of three kinds (detected by column set):
    * EOC (capacity checkup):  contains ``cap_aged_est_Ah``
    * EIS:                     contains ``freq_Hz`` and ``z_amp_mOhm``
    * PULSE:                   contains ``r_ref_1s_mOhm`` (ignored here)

Field mapping / units
---------------------
EIS:
    ``freq_Hz``        -> ``freq`` (Hz)
    ``z_amp_mOhm``     -> impedance magnitude (mOhm)
    ``z_ph_deg``       -> phase (deg)
    ``z_re_comp_mOhm`` / ``z_im_comp_mOhm`` -> compensated re/im (mOhm)
    ``t_avg_degC``     -> ``temperature`` (degC)
    ``soc_nom``        -> ``soc``
    ``cell_id``        -> ``cell_id``
    ``cyc_charged``    -> ``cycle``

    Z_re / Z_im are computed from magnitude+phase (mOhm -> Ohm, /1000):
        Z_re = z_amp_mOhm * cos(z_ph_deg) / 1000
        Z_im = z_amp_mOhm * sin(z_ph_deg) / 1000
    (the compensated columns are preserved as ``Z_re_comp`` / ``Z_im_comp`` in Ohm.)

EOC:
    ``cap_aged_est_Ah`` -> ``capacity`` (Ah)
    ``cell_id``         -> ``cell_id``
    ``cyc_charged``     -> ``cycle`` (used to join to EIS)
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .. import common

logger = logging.getLogger(__name__)

# Authoritative column names from the official config_labels.py
_EIS_FREQ = "freq_Hz"
_EIS_AMP_MOHM = "z_amp_mOhm"
_EIS_PH_DEG = "z_ph_deg"
_EIS_RE_COMP = "z_re_comp_mOhm"
_EIS_IM_COMP = "z_im_comp_mOhm"
_EIS_TEMP = "t_avg_degC"
_EOC_CAP_AH = "cap_aged_est_Ah"
_CELL_ID = "cell_id"
_CYC = "cyc_charged"
_SOC = "soc_nom"


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        return common.read_delimited_auto(path, header=0)
    except Exception:
        return pd.read_csv(path)


def _detect_kind(df: pd.DataFrame) -> str | None:
    cols = set(df.columns)
    if _EIS_FREQ in cols and _EIS_AMP_MOHM in cols:
        return "eis"
    if _EOC_CAP_AH in cols:
        return "eoc"
    return None


def load_kit228(data_root: str | Path) -> pd.DataFrame:
    """Load the KIT 228-cell result data (EIS + capacity) into the unified format."""
    root = Path(data_root)
    csv_files = common.find_files(root, ("*.csv",), required=True)

    eis_frames = []
    eoc_frames = []
    for cf in csv_files:
        df = _read_csv(cf)
        kind = _detect_kind(df)
        if kind == "eis":
            df["_file"] = cf.name
            eis_frames.append(df)
        elif kind == "eoc":
            df["_file"] = cf.name
            eoc_frames.append(df)

    if not eis_frames:
        raise FileNotFoundError(
            f"No EIS CSV files (with '{_EIS_FREQ}') found under {root}. "
            "Please check data_root and that the RADAR result archive is extracted."
        )

    eis = pd.concat(eis_frames, ignore_index=True)

    # --- EIS long format (already long: one row per frequency) ------------ #
    freq = common.to_numeric(eis[_EIS_FREQ])
    amp_ohm = common.to_numeric(eis[_EIS_AMP_MOHM]) / 1000.0
    ph_deg = common.to_numeric(eis[_EIS_PH_DEG])
    zre, zim = common.mag_phase_to_re_im(amp_ohm, ph_deg, "deg")

    out = pd.DataFrame(
        {
            "freq": freq,
            "Z_re": zre,
            "Z_im": zim,
            "cell_id": eis[_CELL_ID] if _CELL_ID in eis.columns else common.MISSING,
            "temperature": (
                common.to_numeric(eis[_EIS_TEMP]) if _EIS_TEMP in eis.columns else common.MISSING
            ),
            "soc": common.to_numeric(eis[_SOC]) if _SOC in eis.columns else common.MISSING,
            "cycle": common.to_numeric(eis[_CYC]) if _CYC in eis.columns else np.nan,
        }
    )
    if _EIS_RE_COMP in eis.columns:
        out["Z_re_comp"] = common.to_numeric(eis[_EIS_RE_COMP]) / 1000.0
        out["Z_im_comp"] = common.to_numeric(eis[_EIS_IM_COMP]) / 1000.0

    # --- capacity join ----------------------------------------------------- #
    if eoc_frames:
        eoc = pd.concat(eoc_frames, ignore_index=True)
        cap = eoc[[_CELL_ID, _CYC, _EOC_CAP_AH]].copy()
        cap[_EOC_CAP_AH] = common.to_numeric(cap[_EOC_CAP_AH])
        cap = cap.drop_duplicates(subset=[_CELL_ID, _CYC])
        # "cell_id" is a shared merge key (kept); "cyc_charged" (right key) is
        # redundant with "cycle" and must be dropped together with the raw
        # capacity column (already copied to "capacity").
        out = out.merge(cap, left_on=["cell_id", "cycle"], right_on=[_CELL_ID, _CYC],
                        how="left", suffixes=("", "_eoc"))
        out["capacity"] = out[_EOC_CAP_AH]
        drop_cols = [c for c in (_CYC, _EOC_CAP_AH) if c in out.columns and c != "cycle"]
        out = out.drop(columns=drop_cols)
    else:
        logger.warning(
            "No EOC (capacity) CSV found; capacity set to '/'. "
            "Ensure the RADAR 'result data' archive (10.35097/1969) is extracted."
        )
        out["capacity"] = common.MISSING

    out = common.finalize(out, "kit228", extra_columns=["Z_re_comp", "Z_im_comp"])
    return out
