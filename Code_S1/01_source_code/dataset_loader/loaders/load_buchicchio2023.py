"""Loader for Buchicchio et al. (2023), IEEE (Samsung ICR18650-26J multi-SOC EIS).

Source
------
Mendeley Data: https://data.mendeley.com/datasets/mbv3bx847g
Article:       https://ieeexplore.ieee.org/abstract/document/9729220/

Original files
--------------
``IMPEDANCE.CSV``  (or similar name containing "impedance"):
    ``MEASURE_ID``      unique id of each EIS measurement
    ``SOC``             state of charge (100..10 %)
    ``BATTERY_ID``      unique battery id
    ``FREQUENCY_ID``    lookup id into the frequencies file
    ``IMPEDANCE_VALUE`` complex impedance in Ohm, format ``(Re{Z}+Im{Z}j)``
``FREQUENCIES.CSV`` (or similar name containing "frequenc"):
    ``FREQUENCY_ID``    frequency id
    ``FREQUENCY_VALUE`` frequency in Hertz

Experimental design (from the source description)
------------------------------------------------
4 Samsung ICR18650-26J cells, SOC in {100,90,80,70,60,50,40,30,20,10} %,
6 repeated measurements per cell, 14 frequencies
[0.05, 0.1, 0.2, 0.4, 1, 2, 4, 10, 20, 40, 100, 200, 400, 1000] Hz.

Field mapping / units
---------------------
* ``FREQUENCY_VALUE`` -> ``freq`` (Hz)
* ``IMPEDANCE_VALUE`` -> ``Z_re`` / ``Z_im`` (Ohm; complex string parsed,
                         sign convention is the source's ``Re+Im j``)
* ``BATTERY_ID``      -> ``cell_id``
* ``SOC``             -> ``soc`` (%)
* ``MEASURE_ID``      -> ``cycle`` (one repeat = one "measurement" index)

Capacity
--------
This is a **SOC estimation** study on brand-new cells; there is no capacity or
aging label in the original dataset, so ``capacity`` is set to ``"/"``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from .. import common

logger = logging.getLogger(__name__)


def _find_impedance_csv(root: Path) -> Path:
    for p in root.rglob("*"):
        if p.suffix.lower() != ".csv":
            continue
        if "impedance" in p.name.lower():
            return p
    raise FileNotFoundError(
        f"No IMPEDANCE CSV found under {root}. Please check data_root ..."
    )


def _find_frequencies_csv(root: Path) -> Path:
    for p in root.rglob("*"):
        if p.suffix.lower() != ".csv":
            continue
        if "frequenc" in p.name.lower():
            return p
    raise FileNotFoundError(
        f"No FREQUENCIES CSV found under {root}. Please check data_root ..."
    )


def _map_columns(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    rename = {}
    for c in df.columns:
        cl = str(c).strip().lower().replace(" ", "_").replace("-", "_")
        if kind == "impedance":
            if cl == "measure_id":
                rename[c] = "measure_id"
            elif cl == "soc":
                rename[c] = "soc"
            elif cl == "battery_id":
                rename[c] = "battery_id"
            elif cl == "frequency_id":
                rename[c] = "frequency_id"
            elif "impedance" in cl and "value" in cl:
                rename[c] = "impedance_value"
        else:  # frequencies
            if cl == "frequency_id":
                rename[c] = "frequency_id"
            elif "frequency" in cl and "value" in cl:
                rename[c] = "freq"
    return df.rename(columns=rename)


def load_buchicchio2023(data_root: str | Path) -> pd.DataFrame:
    """Load the Buchicchio2023 SOC-EIS data into the unified long format."""
    root = Path(data_root)
    imp_path = _find_impedance_csv(root)
    frq_path = _find_frequencies_csv(root)

    imp = common.read_delimited_auto(imp_path, header=0)
    frq = common.read_delimited_auto(frq_path, header=0)
    imp = _map_columns(imp, "impedance")
    frq = _map_columns(frq, "frequencies")

    for col in ("measure_id", "soc", "battery_id", "frequency_id", "impedance_value"):
        if col not in imp.columns:
            raise common.DataFormatError(
                f"Buchicchio IMPEDANCE CSV missing column {col!r}. Found: {list(imp.columns)}"
            )
    if "frequency_id" not in frq.columns or "freq" not in frq.columns:
        raise common.DataFormatError(
            f"Buchicchio FREQUENCIES CSV missing columns. Found: {list(frq.columns)}"
        )

    frq_map = (
        frq[["frequency_id", "freq"]]
        .drop_duplicates("frequency_id")
        .set_index("frequency_id")["freq"]
        .astype(float)
        .to_dict()
    )

    re_, im_ = zip(*imp["impedance_value"].map(common.parse_complex_re_im))
    df = pd.DataFrame(
        {
            "freq": imp["frequency_id"].map(frq_map).astype(float),
            "Z_re": list(re_),
            "Z_im": list(im_),
            "cell_id": imp["battery_id"],
            "soc": pd.to_numeric(imp["soc"], errors="coerce"),
            "cycle": pd.to_numeric(imp["measure_id"], errors="coerce"),
            "temperature": common.MISSING,
        }
    )
    # no capacity / aging in the original dataset
    df["capacity"] = common.MISSING
    return common.finalize(df, "buchicchio2023")
