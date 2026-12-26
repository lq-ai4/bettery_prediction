"""Loader for the KIT 228-cell dataset (Luh & Blank, Scientific Data 11, 1004).

Reads the RADAR4KIT result archive ``10.35097-1969.tar`` (which contains
``cell_eisv2.zip`` + ``cell_eocv2.zip``) directly, without requiring the user to
pre-extract anything.

Verified data structure
-----------------------
* ``cell_eisv2.zip`` -> 240 ``cell_eisv2_P{NNN}_{M}_S{XX}_C{YY}.csv`` files,
  semicolon-separated.  One file = one (cell, sequence, checkup) measurement
  containing several cycles (``cyc_charged``) x SOC (``soc_nom`` in {10,30,50,70,90})
  x ~840 frequency points.  Key columns: ``freq_Hz``, ``z_re_comp_mOhm``,
  ``z_im_comp_mOhm`` (compensated impedance, mOhm), ``t_avg_degC``, ``soc_nom``,
  ``cyc_charged``, ``valid``.
* ``cell_eocv2.zip`` -> 240 ``cell_eocv2_P{NNN}_{M}_S{XX}_C{YY}.csv`` files with
  the capacity-checkup time series.  Key columns: ``cap_aged_est_Ah`` (aged
  capacity estimate, Ah) and ``soh_cap`` (SOH, **percent**).

Sign / units / SOH conventions
------------------------------
* Impedance: compensated ``z_re_comp_mOhm`` / ``z_im_comp_mOhm`` (the fixture-
  compensated cell impedance) are used as ``Z_re`` / ``Z_im``, mOhm -> Ohm (/1000).
  ``z_im_comp_mOhm`` is already the physical ``Im(Z)`` (negative at low frequency).
* ``soc_nom`` is the nominal SOC (10-90 %).
* SOH: the official ``soh_cap`` (percent) is converted to a fraction
  (``/100``) as ``SOH_official``; ``capacity_Ah = cap_aged_est_Ah`` (last value of
  the checkup).  ``soh_basis = "soh_cap (capacity-based, %)"``.

Cell identity
-------------
The filename ``P{NNN}_{M}`` (parameter id + parameter nr) uniquely identifies a
cell; ``cell_id`` is set to ``"P{NNN}_{M}"``.  The (sequence ``S``, checkup ``C``)
are preserved inside ``spectrum_id`` / ``source_file``.
"""

from __future__ import annotations

import io
import re
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

logger = __import__("logging").getLogger(__name__)

_TAR_NAME = "10.35097-1969.tar"
_EIS_ZIP = "cell_eisv2.zip"
_EOC_ZIP = "cell_eocv2.zip"
_FNAME_RE = re.compile(r"cell_(?:eis|eoc)v2_P(\d+)_(\d+)_S(\d+)_C(\d+)\.csv")

# KIT cell nominal capacity (Ah).  From the official data-structure description:
# ``soh_cap`` is rescaled so that SOH = 0 at 40 % (cycling) / 50 % (checkup) of
# the *nominal* capacity, and the documented ``cap_aged_est_Ah`` range (0.6-3.6)
# is consistent with a 3.0 Ah nominal cell.  We use 3.0 Ah to compute the
# standard (non-rescaled) SOH = cap_aged_est / nominal.
NOMINAL_CAPACITY_AH = 3.0


def _extract_zip_from_tar(tar_path: Path, zip_name: str, dest_dir: Path) -> Path:
    dest = dest_dir / zip_name
    if dest.exists():
        return dest
    with tarfile.open(tar_path) as t:
        member = None
        for m in t.getmembers():
            if m.name.endswith(zip_name):
                member = m
                break
        if member is None:
            raise FileNotFoundError(f"{zip_name} not found inside {tar_path.name}")
        data = t.extractfile(member).read()
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return dest


def _parse_eoc(eoc_zip: Path) -> dict[tuple, dict]:
    """Return {(cell, S, C): {capacity_Ah, soh, age_temp}} from the EOC files.

    ``cap_aged_est_Ah`` is the cell's estimated full capacity (Ah); ``soh_cap``
    is the KIT rescaled SOH (percent; 0 % = 40/50 % of nominal).
    """
    zf = zipfile.ZipFile(eoc_zip)
    out: dict[tuple, dict] = {}
    for name in zf.namelist():
        m = _FNAME_RE.match(Path(name).name)
        if not m:
            continue
        cell = f"P{int(m.group(1)):03d}_{m.group(2)}"
        key = (cell, m.group(3), m.group(4))
        df = pd.read_csv(io.BytesIO(zf.read(name)), sep=";", low_memory=False)
        nn = df.dropna(subset=["cap_aged_est_Ah"])
        if nn.empty:
            out[key] = {"capacity_Ah": np.nan, "soh": np.nan, "age_temp": np.nan}
            continue
        cap = float(nn["cap_aged_est_Ah"].iloc[-1])
        soh = float(nn["soh_cap"].iloc[-1]) / 100.0 if pd.notna(nn["soh_cap"].iloc[-1]) else np.nan
        age_temp = float(df["age_temp"].dropna().iloc[0]) if "age_temp" in df and df["age_temp"].notna().any() else np.nan
        out[key] = {"capacity_Ah": cap, "soh": soh, "age_temp": age_temp}
    return out


def _parse_eis(eis_zip: Path, eoc_lookup: dict[tuple, dict]) -> pd.DataFrame:
    zf = zipfile.ZipFile(eis_zip)
    frames = []
    for name in zf.namelist():
        m = _FNAME_RE.match(Path(name).name)
        if not m:
            continue
        cell = f"P{int(m.group(1)):03d}_{m.group(2)}"
        S, C = m.group(3), m.group(4)

        df = pd.read_csv(io.BytesIO(zf.read(name)), sep=";", low_memory=False)
        if df.empty:
            continue

        # compensated impedance (mOhm -> Ohm)
        z_re = pd.to_numeric(df["z_re_comp_mOhm"], errors="coerce").to_numpy(dtype=float) / 1000.0
        z_im = pd.to_numeric(df["z_im_comp_mOhm"], errors="coerce").to_numpy(dtype=float) / 1000.0
        freq = pd.to_numeric(df["freq_Hz"], errors="coerce").to_numpy(dtype=float)
        soc = pd.to_numeric(df["soc_nom"], errors="coerce").to_numpy(dtype=float)
        temp = pd.to_numeric(df["t_avg_degC"], errors="coerce").to_numpy(dtype=float)
        cyc = pd.to_numeric(df["cyc_charged"], errors="coerce").to_numpy(dtype=float)

        eoc = eoc_lookup.get((cell, S, C), {})
        cap = eoc.get("capacity_Ah", np.nan)
        soh = eoc.get("soh", np.nan)
        age_temp = eoc.get("age_temp", np.nan)
        soh_calc = cap / NOMINAL_CAPACITY_AH if (np.isfinite(cap) and NOMINAL_CAPACITY_AH > 0) else np.nan

        n = len(freq)
        frames.append(pd.DataFrame({
            "cell_id": [cell] * n,
            "spectrum_id": [f"{cell}_S{S}_C{C}_cyc{int(c) if np.isfinite(c) else 'x'}_soc{int(s) if np.isfinite(s) else 'x'}"
                            for c, s in zip(cyc, soc)],
            "cycle_number": cyc,
            "soc": soc,
            "eis_temperature": temp,
            "aging_temperature": [age_temp] * n,
            "aging_day": [np.nan] * n,
            "frequency": freq,
            "Z_re": z_re,
            "Z_im": z_im,
            "capacity_Ah": [cap] * n,
            "SOH_calculated": [soh_calc] * n,
            "SOH_official": [soh] * n,
            "soh_basis": ["capacity/nominal (cap_aged_est_Ah / 3.0 Ah)"] * n,
            "source_file": [Path(name).name] * n,
        }))

    if not frames:
        raise FileNotFoundError(f"No KIT EIS rows parsed from {eis_zip}")
    out = pd.concat(frames, ignore_index=True)
    out["dataset"] = "kit"
    return out


def load_kit(data_root: str | Path) -> pd.DataFrame:
    root = Path(data_root)
    tar_path = root / _TAR_NAME
    if not tar_path.exists():
        raise FileNotFoundError(
            f"KIT result archive {_TAR_NAME} not found under {root}. "
            "Download DOI 10.35097/1969 (result data)."
        )

    # extract the two inner ZIPs to a local cache dir
    cache_dir = Path.cwd() / "kit_inputs"
    eis_zip = _extract_zip_from_tar(tar_path, _EIS_ZIP, cache_dir)
    eoc_zip = _extract_zip_from_tar(tar_path, _EOC_ZIP, cache_dir)

    logger.info("KIT: parsing %s + %s", eis_zip.name, eoc_zip.name)
    eoc_lookup = _parse_eoc(eoc_zip)
    df = _parse_eis(eis_zip, eoc_lookup)
    return df
