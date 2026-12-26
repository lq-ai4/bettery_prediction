"""Data-quality control for individual EIS spectra.

A "spectrum" is the set of frequency points sharing the same ``spectrum_id``
(cell + aging_stage + soc + measurement temperature).  QC flags per spectrum:

    PASS, MISSING_DATA, DUPLICATE_FREQ, INVALID_FREQ, NON_NUMERIC
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def make_spectrum_id(cell_id, aging_stage, soc, temperature) -> str:
    """Deterministic spectrum identifier.

    Format: ``{cell_id}_d{days}_soc{soc}_T{temp}``, e.g. ``S5_d20_soc50_T25``.
    """

    def _fmt(v):
        f = float(v)
        return str(int(f)) if f == int(f) else str(f)

    return (
        f"{cell_id}_d{_fmt(aging_stage)}_soc{_fmt(soc)}_T{_fmt(temperature)}"
    )


def qc_spectrum(freq, z_re, z_im) -> dict:
    """Run QC on one spectrum's (freq, Z_re, Z_im) vectors.

    Returns a dict of QC fields and the cleaned vectors (sorted, duplicates
    averaged).  Frequencies must be strictly > 0.
    """
    freq = np.asarray(freq, dtype=float)
    z_re = np.asarray(z_re, dtype=float)
    z_im = np.asarray(z_im, dtype=float)

    flags = []

    n_raw = len(freq)
    n_freq_unique = len(np.unique(freq))
    has_duplicate = n_raw > n_freq_unique

    # non-numeric / infinite
    finite = np.isfinite(freq) & np.isfinite(z_re) & np.isfinite(z_im)
    if not finite.all():
        flags.append("NON_NUMERIC")

    # invalid frequency (<= 0)
    if (freq <= 0).any():
        flags.append("INVALID_FREQ")

    freq, z_re, z_im = freq[finite & (freq > 0)], z_re[finite & (freq > 0)], z_im[finite & (freq > 0)]

    # average technical duplicate frequencies (keep values, note in flag)
    if has_duplicate:
        flags.append("DUPLICATE_FREQ")
        df = pd.DataFrame({"freq": freq, "z_re": z_re, "z_im": z_im})
        df = df.groupby("freq", as_index=False).agg(
            z_re=("z_re", "mean"), z_im=("z_im", "mean")
        )
        freq = df["freq"].to_numpy()
        z_re = df["z_re"].to_numpy()
        z_im = df["z_im"].to_numpy()

    # sort descending frequency (high -> low) for a consistent convention
    order = np.argsort(freq)[::-1]
    freq, z_re, z_im = freq[order], z_re[order], z_im[order]

    if len(freq) == 0:
        flags.append("MISSING_DATA")

    flag = "PASS" if not flags else "|".join(sorted(set(flags)))

    return {
        "qc_flag": flag,
        "qc_n_freq": int(len(freq)),
        "qc_n_freq_raw": int(n_raw),
        "qc_freq_min": float(freq.min()) if len(freq) else np.nan,
        "qc_freq_max": float(freq.max()) if len(freq) else np.nan,
        "qc_duplicate_freq": bool(has_duplicate),
        "freq": freq,
        "z_re": z_re,
        "z_im": z_im,
    }
