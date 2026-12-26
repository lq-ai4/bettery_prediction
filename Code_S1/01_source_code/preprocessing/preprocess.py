"""Main EIS preprocessing + feature extraction pipeline (Stanford 22-cell).

Pipeline
--------
raw EIS -> load (reuse dataset_loader) -> QC per spectrum -> dedup/clean
        -> direct features (statistical / Nyquist / band / fixed-freq)
        -> ECM fitting (Randles + two-time-constant) with AIC/BIC selection
        -> merge capacity / SOH -> output long & feature tables.

Usage
-----
    python -m preprocessing.preprocess --data-root ./data/stanford --output-dir ./processed
or programmatically:
    from preprocessing.preprocess import run_preprocessing
    df_clean, df_features, summary = run_preprocessing(data_root, output_dir)
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from . import ecm_fitting, ecm_models, feature_extraction, quality_control
from . import eis_utils

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Capacity / SOH lookup from the FCC workbook
# --------------------------------------------------------------------------- #
def read_fcc_capacity_soh(data_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read discharge capacity (Ah) and official SOH from the FCC workbook.

    Returns (capacity_df, soh_df) with columns ``days, cell_id, value``.
    """
    fcc = data_root / "Capacity_data" / "FCC by charge_discharge method.xlsx"
    if not fcc.exists():
        alt = list(data_root.rglob("*FCC*.xlsx"))
        if not alt:
            raise FileNotFoundError(f"FCC capacity workbook not found under {data_root}")
        fcc = alt[0]

    raw = pd.read_excel(fcc, sheet_name="Discharge capacity", header=None)

    header_rows = [
        i for i in range(len(raw))
        if str(raw.iloc[i, 0]).strip().lower() == "cycle days"
    ]
    if not header_rows:
        raise ValueError("Could not locate 'Cycle days' header rows in FCC workbook.")

    def read_block(hdr_idx: int) -> pd.DataFrame:
        header = [str(raw.iloc[hdr_idx, j]).strip() for j in range(raw.shape[1])]
        cell_cols = {j: h for j, h in enumerate(header) if h.startswith("S") and h[1:].isdigit()}
        rows = []
        for i in range(hdr_idx + 1, len(raw)):
            try:
                days = float(raw.iloc[i, 0])
            except (TypeError, ValueError):
                break
            for j, cell in cell_cols.items():
                try:
                    v = float(raw.iloc[i, j])
                except (TypeError, ValueError):
                    v = np.nan
                rows.append({"days": days, "cell_id": cell, "value": v})
        return pd.DataFrame(rows)

    cap_df = read_block(header_rows[0])
    soh_df = read_block(header_rows[1]) if len(header_rows) > 1 else pd.DataFrame(columns=["days", "cell_id", "value"])
    return cap_df, soh_df


def _build_soh(cap_df: pd.DataFrame) -> pd.DataFrame:
    """SOH_calculated = Q / Q_reference, Q_reference = capacity at day 0 per cell."""
    ref = cap_df[cap_df["days"] == config.SOH_REFERENCE_STAGE][["cell_id", "value"]].rename(
        columns={"value": "q_ref"}
    )
    merged = cap_df.merge(ref, on="cell_id", how="left")
    merged["soh_calculated"] = merged["value"] / merged["q_ref"]
    return merged[["days", "cell_id", "value", "soh_calculated"]]


# --------------------------------------------------------------------------- #
# Unified ECM feature mapping
# --------------------------------------------------------------------------- #
def _unified_ecm_features(best: dict, model: str, res_randles: dict, res_two: dict) -> dict:
    """Map the selected ECM to a neutral unified feature schema."""
    f = {
        "ecm_model": model,
        "ecm_fit_success": bool(best["fit_success"]) if best else False,
        "ecm_Rs": np.nan, "ecm_L": np.nan, "ecm_R1": np.nan, "ecm_Q1": np.nan,
        "ecm_alpha1": np.nan, "ecm_R2": np.nan, "ecm_Q2": np.nan, "ecm_alpha2": np.nan,
        "ecm_sigma_w": np.nan,
        "ecm_tau1": np.nan, "ecm_tau2": np.nan, "ecm_fchar1": np.nan, "ecm_fchar2": np.nan,
        "ecm_rmse": np.nan, "ecm_rmse_real": np.nan, "ecm_rmse_imag": np.nan,
        "ecm_r2_real": np.nan, "ecm_r2_imag": np.nan, "ecm_aic": np.nan, "ecm_bic": np.nan,
    }
    if best is None or not best.get("fit_success"):
        return f

    f["ecm_Rs"] = best["Rs"]
    f["ecm_L"] = best["L"]
    f["ecm_sigma_w"] = best["sigma_w"]
    f["ecm_rmse"] = best["rmse_complex"]
    f["ecm_rmse_real"] = best["rmse_real"]
    f["ecm_rmse_imag"] = best["rmse_imag"]
    f["ecm_r2_real"] = best["r2_real"]
    f["ecm_r2_imag"] = best["r2_imag"]
    f["ecm_aic"] = best["aic"]
    f["ecm_bic"] = best["bic"]

    if model == "randles":
        f["ecm_R1"] = best["Rct"]
        f["ecm_Q1"] = best["Q"]
        f["ecm_alpha1"] = best["alpha"]
        f["ecm_tau1"] = eis_utils.rcpe_tau_effective(best["Rct"], best["Q"], best["alpha"])
        f["ecm_fchar1"] = eis_utils.rcpe_char_frequency(best["Rct"], best["Q"], best["alpha"])
    else:  # two_rc
        f["ecm_R1"] = best["R1"]
        f["ecm_Q1"] = best["Q1"]
        f["ecm_alpha1"] = best["alpha1"]
        f["ecm_R2"] = best["R2"]
        f["ecm_Q2"] = best["Q2"]
        f["ecm_alpha2"] = best["alpha2"]
        f["ecm_tau1"] = eis_utils.rcpe_tau_effective(best["R1"], best["Q1"], best["alpha1"])
        f["ecm_fchar1"] = eis_utils.rcpe_char_frequency(best["R1"], best["Q1"], best["alpha1"])
        f["ecm_tau2"] = eis_utils.rcpe_tau_effective(best["R2"], best["Q2"], best["alpha2"])
        f["ecm_fchar2"] = eis_utils.rcpe_char_frequency(best["R2"], best["Q2"], best["alpha2"])
    return f


def _fit_ecm_pair(freq, z_re, z_im) -> tuple[dict, dict, dict, str]:
    """Fit both models, return (unified_features, res_randles, res_two, best_model)."""
    res_randles = ecm_fitting.fit_ecm(freq, z_re, z_im, "randles")
    res_two = ecm_fitting.fit_ecm(freq, z_re, z_im, "two_rc")

    candidates = []
    if res_randles["fit_success"]:
        candidates.append(("randles", res_randles))
    if res_two["fit_success"]:
        candidates.append(("two_rc", res_two))

    if not candidates:
        best, model = None, "none"
    else:
        # choose by AIC (lower is better); BIC reported as well
        model, best = min(candidates, key=lambda c: c[1]["aic"])

    unified = _unified_ecm_features(best, model, res_randles, res_two)
    return unified, res_randles, res_two, model


# --------------------------------------------------------------------------- #
# Core per-spectrum processing
# --------------------------------------------------------------------------- #
def _process_spectrum(key, group: pd.DataFrame, cap_lookup: dict, soh_lookup: dict,
                      do_ecm: bool) -> tuple[dict, dict, pd.DataFrame]:
    """Process one spectrum group -> (feature_row, ecm_row, clean_long_rows)."""
    cell_id, aging_stage, soc, temperature = key

    qc = quality_control.qc_spectrum(group["freq"].to_numpy(), group["Z_re"].to_numpy(),
                                     group["Z_im"].to_numpy())
    freq, z_re, z_im = qc.pop("freq"), qc.pop("z_re"), qc.pop("z_im")

    meta = {
        "cell_id": cell_id,
        "aging_stage": float(aging_stage),
        "cycle": float(aging_stage),
        "soc": float(soc),
        "eis_temperature": float(temperature),
        "aging_temperature": config.AGING_TEMPERATURE_DEGC,
    }

    cap = cap_lookup.get((cell_id, float(aging_stage)), np.nan)
    soh_off = soh_lookup.get((cell_id, float(aging_stage)), np.nan)
    q_ref = cap_lookup.get((cell_id, config.SOH_REFERENCE_STAGE), np.nan)
    soh_calc = cap / q_ref if np.isfinite(cap) and np.isfinite(q_ref) and q_ref != 0 else np.nan

    row = {**meta, "capacity_Ah": cap, "SOH_calculated": soh_calc, "SOH_official": soh_off}

    if len(freq) == 0:
        # no valid points -> direct features all NaN
        row.update({k: np.nan for k in feature_extraction.extract_direct_features(
            np.array([]), np.array([]), np.array([]))})
        ecm_row = None
    else:
        row.update(feature_extraction.extract_direct_features(freq, z_re, z_im))

    # ECM
    if do_ecm and len(freq) > 0:
        unified, res_r, res_t, best_model = _fit_ecm_pair(freq, z_re, z_im)
        row.update(unified)
        row["qc_ecm_rmse"] = unified["ecm_rmse"]
        row["qc_ecm_success"] = unified["ecm_fit_success"]
        ecm_row = {"cell_id": cell_id, "aging_stage": float(aging_stage),
                   "soc": float(soc), "eis_temperature": float(temperature),
                   "best_model": best_model,
                   **{f"randles_{k}": v for k, v in res_r.items()},
                   **{f"tworc_{k}": v for k, v in res_t.items()}}
    else:
        row["qc_ecm_rmse"] = np.nan
        row["qc_ecm_success"] = np.nan
        ecm_row = None

    # QC fields
    row.update({k: qc[k] for k in qc})

    # clean long rows
    clean_rows = []
    for f, re, im in zip(freq, z_re, z_im):
        clean_rows.append({**meta, "freq": f, "Z_re": re, "Z_im": im,
                           "capacity_Ah": cap, "SOH_calculated": soh_calc,
                           "SOH_official": soh_off})
    clean_df = pd.DataFrame(clean_rows)

    return row, ecm_row, clean_df


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def preprocess_dataframe(df_long: pd.DataFrame, data_root: str | Path | None = None,
                         do_ecm: bool = True, verbose: bool = True,
                         max_spectra: int | None = None):
    """Run the pipeline given an already-loaded long-format DataFrame.

    ``df_long`` must contain columns ``cell_id, cycle(=days), soc, temperature,
    freq, Z_re, Z_im`` (as produced by ``dataset_loader.loaders.load_stanford``).
    If ``data_root`` is provided, capacity and official SOH are re-read from the
    FCC workbook; otherwise ``df_long["capacity"]`` is used for capacity.
    """
    df = df_long.copy()

    # aging stage = days; measurement temperature from filename
    if "days" in df.columns:
        df["aging_stage"] = df["days"]
    elif "cycle" in df.columns:
        df["aging_stage"] = df["cycle"]
    df["eis_temperature"] = df["temperature"]

    df["spectrum_id"] = [
        quality_control.make_spectrum_id(r.cell_id, r.aging_stage, r.soc, r.temperature)
        for r in df.itertuples()
    ]

    # capacity / SOH lookup
    cap_lookup, soh_lookup = {}, {}
    if data_root is not None:
        cap_df, soh_df = read_fcc_capacity_soh(Path(data_root))
        cap_df = cap_df.dropna(subset=["value"])
        cap_lookup = {(r.cell_id, float(r.days)): float(r.value) for r in cap_df.itertuples()}
        soh_df = soh_df.dropna(subset=["value"])
        soh_lookup = {(r.cell_id, float(r.days)): float(r.value) for r in soh_df.itertuples()}
    else:
        # fall back to capacity already matched by the loader
        cap_sub = df[["cell_id", "aging_stage", "capacity"]].drop_duplicates()
        for r in cap_sub.itertuples():
            if pd.notna(r.capacity):
                cap_lookup[(r.cell_id, float(r.aging_stage))] = float(r.capacity)

    feature_rows, ecm_rows, clean_parts = [], [], []
    grouped = df.groupby(["cell_id", "aging_stage", "soc", "temperature"], dropna=False)
    n_spectra = grouped.ngroups
    for key, group in grouped:
        if max_spectra is not None and len(feature_rows) >= max_spectra:
            break
        row, ecm_row, clean_df = _process_spectrum(key, group, cap_lookup, soh_lookup, do_ecm)
        row["spectrum_id"] = quality_control.make_spectrum_id(*key)
        feature_rows.append(row)
        if ecm_row is not None:
            ecm_row["spectrum_id"] = quality_control.make_spectrum_id(*key)
            ecm_rows.append(ecm_row)
        if clean_df is not None and len(clean_df):
            clean_df["spectrum_id"] = quality_control.make_spectrum_id(*key)
            clean_parts.append(clean_df)

    df_features = pd.DataFrame(feature_rows)
    df_clean = pd.concat(clean_parts, ignore_index=True) if clean_parts else pd.DataFrame()
    df_ecm = pd.DataFrame(ecm_rows) if ecm_rows else pd.DataFrame()

    summary = _summarize(df_clean, df_features, df_ecm, do_ecm)
    return df_clean, df_features, df_ecm, summary


def _summarize(df_clean, df_features, df_ecm, do_ecm) -> dict:
    s = {}
    s["n_cells"] = int(df_features["cell_id"].nunique()) if "cell_id" in df_features else 0
    s["n_spectra"] = int(len(df_features))
    s["n_aging_stages"] = int(df_features["aging_stage"].nunique()) if "aging_stage" in df_features else 0
    s["soc_values"] = sorted(df_features["soc"].dropna().unique().tolist())
    s["eis_temperature_values"] = sorted(df_features["eis_temperature"].dropna().unique().tolist())
    s["aging_temperature_values"] = sorted(df_features["aging_temperature"].dropna().unique().tolist())
    cap = pd.to_numeric(df_features["capacity_Ah"], errors="coerce")
    soh = pd.to_numeric(df_features["SOH_calculated"], errors="coerce")
    s["capacity_range"] = (float(cap.min()), float(cap.max())) if cap.notna().any() else (np.nan, np.nan)
    s["soh_range"] = (float(soh.min()), float(soh.max())) if soh.notna().any() else (np.nan, np.nan)
    if "freq" in df_clean.columns and df_clean["freq"].notna().any():
        s["frequency_range"] = (float(df_clean["freq"].min()), float(df_clean["freq"].max()))
    else:
        s["frequency_range"] = (np.nan, np.nan)
    s["median_n_freq_per_spectrum"] = float(df_features["qc_n_freq"].median()) if "qc_n_freq" in df_features else np.nan
    s["valid_spectra"] = int((df_features["qc_flag"] == "PASS").sum()) if "qc_flag" in df_features else 0
    if "qc_flag" in df_features:
        s["n_spectra_duplicate_flagged"] = int(df_features["qc_flag"].str.contains("DUPLICATE_FREQ", na=False).sum())
        bad = df_features["qc_flag"].str.contains("MISSING_DATA|INVALID_FREQ|NON_NUMERIC", na=False)
        s["invalid_spectra"] = int(bad.sum())
    else:
        s["n_spectra_duplicate_flagged"] = 0
        s["invalid_spectra"] = 0
    s["missing_capacity"] = int(cap.isna().sum())
    s["missing_soh"] = int(soh.isna().sum())
    if do_ecm and "ecm_fit_success" in df_features:
        s["ecm_fit_success_rate"] = float(df_features["ecm_fit_success"].mean())
    else:
        s["ecm_fit_success_rate"] = np.nan
    s["n_features_total"] = len(df_features.columns)
    return s


# --------------------------------------------------------------------------- #
# Feature groups
# --------------------------------------------------------------------------- #
def build_feature_groups(df_features: pd.DataFrame) -> dict:
    """Return FEATURE_GROUPS mapping group name -> list of columns."""
    return {
        "ecm": [c for c in df_features.columns if c.startswith("ecm_")],
        "statistical": [c for c in df_features.columns if c.startswith("stat_")],
        "nyquist": [c for c in df_features.columns if c.startswith("nyq_")],
        "frequency_band": [c for c in df_features.columns if c.startswith("band_")],
        "fixed_frequency": [c for c in df_features.columns if c.startswith("f_")],
        "qc": [c for c in df_features.columns if c.startswith("qc_")],
        "metadata": ["spectrum_id", "cell_id", "aging_stage", "cycle", "soc",
                     "eis_temperature", "aging_temperature", "capacity_Ah",
                     "SOH_calculated", "SOH_official"],
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def run_preprocessing(data_root: str | Path, output_dir: str | Path,
                      do_ecm: bool = True, max_spectra: int | None = None,
                      save_plots: bool = False):
    """Full pipeline from disk: load -> preprocess -> write outputs."""
    from dataset_loader.loaders import load_stanford

    data_root = Path(data_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading Stanford EIS from %s", data_root)
    df_long = load_stanford(data_root)

    df_clean, df_features, df_ecm, summary = preprocess_dataframe(
        df_long, data_root=data_root, do_ecm=do_ecm, max_spectra=max_spectra
    )

    # write outputs (never overwrite the raw data)
    df_clean.to_csv(output_dir / "eis_clean_long.csv", index=False)
    df_features.to_csv(output_dir / "eis_features.csv", index=False)
    if len(df_ecm):
        df_ecm.to_csv(output_dir / "ecm_fit_results.csv", index=False)
    pd.DataFrame([summary]).to_csv(output_dir / "preprocessing_summary.csv", index=False)

    if save_plots:
        from . import plot_qc
        plot_qc.make_plots(df_clean, df_features, output_dir / "figures")

    return df_clean, df_features, df_ecm, summary


def _print_summary(summary: dict) -> None:
    print("\n" + "=" * 60)
    print("PREPROCESSING SUMMARY")
    print("=" * 60)
    for k, v in summary.items():
        print(f"  {k}: {v}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Stanford EIS preprocessing pipeline")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--no-ecm", action="store_true", help="skip ECM fitting")
    ap.add_argument("--max-spectra", type=int, default=None, help="limit spectra (for testing)")
    ap.add_argument("--save-plots", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    df_clean, df_features, df_ecm, summary = run_preprocessing(
        args.data_root, args.output_dir, do_ecm=not args.no_ecm,
        max_spectra=args.max_spectra, save_plots=args.save_plots
    )
    _print_summary(summary)
    print("\nfeatures shape:", df_features.shape)
    print("feature columns:", df_features.columns.tolist())
    print("clean long shape:", df_clean.shape)


if __name__ == "__main__":
    main()
