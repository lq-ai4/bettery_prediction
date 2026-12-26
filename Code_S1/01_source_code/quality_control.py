"""Per-spectrum quality control.

A "spectrum" = the frequency points sharing one ``spectrum_id``.  QC flags:

    PASS, DUPLICATE_FREQ, INVALID_FREQ, NON_NUMERIC, OUTLIER_SUSPECTED,
    MISSING_DATA

(``ECM_FAILED`` / ``MISSING_CAPACITY`` are appended later in the pipeline after
ECM fitting / capacity matching.)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import OUTLIER_Z_MAG_MAX


def make_spectrum_id(cell_id, aging_stage, soc, temperature) -> str:
    """Deterministic spectrum identifier.

    Format: ``{cell_id}_d{days}_soc{soc}_T{temp}``, e.g. ``S5_d20_soc50_T25``.
    """

    def _fmt(v):
        f = float(v)
        return str(int(f)) if f == int(f) else str(f)

    return f"{cell_id}_d{_fmt(aging_stage)}_soc{_fmt(soc)}_T{_fmt(temperature)}"


def qc_spectrum(df_spectrum: pd.DataFrame) -> dict:
    """Run QC on one spectrum DataFrame (columns ``freq, Z_re, Z_im``).

    Returns a dict of ``qc_*`` fields plus the cleaned sorted arrays under keys
    ``freq``, ``Z_re``, ``Z_im``.  Duplicate frequencies (technical repeats) are
    averaged and flagged; nothing is silently deleted.
    """
    freq = pd.to_numeric(df_spectrum["freq"], errors="coerce").to_numpy(dtype=float)
    z_re = pd.to_numeric(df_spectrum["Z_re"], errors="coerce").to_numpy(dtype=float)
    z_im = pd.to_numeric(df_spectrum["Z_im"], errors="coerce").to_numpy(dtype=float)

    flags: list[str] = []

    n_raw = len(freq)
    n_freq_unique = len(np.unique(freq))
    has_duplicate = n_raw > n_freq_unique

    finite = np.isfinite(freq) & np.isfinite(z_re) & np.isfinite(z_im)
    if not finite.all():
        flags.append("NON_NUMERIC")

    if (freq <= 0).any():
        flags.append("INVALID_FREQ")

    # keep only finite, positive-frequency points
    keep = finite & (freq > 0)
    freq, z_re, z_im = freq[keep], z_re[keep], z_im[keep]

    # average technical duplicate frequencies
    if has_duplicate:
        flags.append("DUPLICATE_FREQ")
        tmp = pd.DataFrame({"freq": freq, "z_re": z_re, "z_im": z_im})
        tmp = tmp.groupby("freq", as_index=False).agg(z_re=("z_re", "mean"), z_im=("z_im", "mean"))
        freq = tmp["freq"].to_numpy()
        z_re = tmp["z_re"].to_numpy()
        z_im = tmp["z_im"].to_numpy()

    # sort descending frequency (high -> low) for a consistent convention
    order = np.argsort(freq)[::-1]
    freq, z_re, z_im = freq[order], z_re[order], z_im[order]

    if len(freq) == 0:
        flags.append("MISSING_DATA")

    # outlier sanity check (unphysical negative resistance / huge magnitude)
    if len(z_re) and ((z_re <= 0).any() or (np.hypot(z_re, z_im) > OUTLIER_Z_MAG_MAX).any()):
        flags.append("OUTLIER_SUSPECTED")

    flag = "PASS" if not flags else "|".join(sorted(set(flags)))

    return {
        "qc_flag": flag,
        "qc_n_freq": int(len(freq)),
        "qc_n_freq_raw": int(n_raw),
        "qc_freq_min": float(freq.min()) if len(freq) else np.nan,
        "qc_freq_max": float(freq.max()) if len(freq) else np.nan,
        "qc_duplicate_freq": bool(has_duplicate),
        "qc_missing_freq": int(n_raw - n_freq_unique),
        "freq": freq,
        "Z_re": z_re,
        "Z_im": z_im,
    }
