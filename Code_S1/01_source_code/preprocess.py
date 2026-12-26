"""Unified preprocessing + feature-extraction pipeline for multiple EIS datasets.

Loads a dataset via its loader (``dataset_loader``), runs per-spectrum quality
control, extracts the shared feature set (statistical / Nyquist / frequency-band /
fixed-frequency / ECM), merges capacity & SOH labels, and writes a unified long
table, a feature table and a preprocessing summary.

Usage
-----
.. code-block:: powershell

    python preprocess.py --dataset stanford --data-root "...\\raw_datasets\\Stanford" --output-dir "./processed/stanford"
    python preprocess.py --dataset zhang2020 --data-root "...\\Zhang 2020" --output-dir "./processed/zhang2020"
    python preprocess.py --dataset denso --data-root "...\\raw_datasets\\Denso" --output-dir "./processed/denso"
    python preprocess.py --dataset niri --data-root "...\\NiriWarwick" --output-dir "./processed/niri"
    python preprocess.py --dataset all
"""

from __future__ import annotations

import mimetypes
mimetypes.MimeTypes.read_windows_registry = lambda self, *a, **kw: None
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from config import OUTLIER_Z_MAG_MAX
from features import DIRECT_EXTRACTORS, build_feature_groups, extract_ecm_features
from features.utils import calc_phase, calc_zmag
from quality_control import qc_spectrum

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Feature extraction per spectrum
# --------------------------------------------------------------------------- #
def _process_spectrum(spectrum_id: str, group: pd.DataFrame, do_ecm: bool) -> tuple[dict, dict]:
    """QC + features for one spectrum group (one row per frequency point)."""
    meta = group.iloc[0]

    df_spec = pd.DataFrame({
        "freq": group["frequency"].to_numpy(dtype=float),
        "Z_re": group["Z_re"].to_numpy(dtype=float),
        "Z_im": group["Z_im"].to_numpy(dtype=float),
    })
    qc = qc_spectrum(df_spec)
    freq, z_re, z_im = qc.pop("freq"), qc.pop("Z_re"), qc.pop("Z_im")

    row = {
        "dataset": meta.get("dataset"),
        "cell_id": meta.get("cell_id"),
        "spectrum_id": spectrum_id,
        "cycle_number": meta.get("cycle_number", np.nan),
        "aging_day": meta.get("aging_day", np.nan),
        "soc": meta.get("soc", np.nan),
        "eis_temperature": meta.get("eis_temperature", np.nan),
        "aging_temperature": meta.get("aging_temperature", np.nan),
        "capacity_Ah": meta.get("capacity_Ah", np.nan),
        "SOH_calculated": meta.get("SOH_calculated", np.nan),
        "SOH_official": meta.get("SOH_official", np.nan),
        "soh_basis": meta.get("soh_basis", ""),
        "source_file": meta.get("source_file", ""),
    }
    # unified modelling target: actual-capacity SOH if available, else official
    # relative-capacity label.  Kept separate from SOH_calculated/SOH_official.
    row["target_soh"] = (
        row["SOH_calculated"] if np.isfinite(row["SOH_calculated"]) else row["SOH_official"]
    )

    df_spec_clean = pd.DataFrame({"freq": freq, "Z_re": z_re, "Z_im": z_im})
    for fn in DIRECT_EXTRACTORS:
        row.update(fn(df_spec_clean))

    ecm_row = None
    if do_ecm and len(freq) >= 5:
        try:
            unified, res_r, res_t, best_model = extract_ecm_features(df_spec_clean)
            row.update(unified)
            row["qc_ecm_success"] = unified["ecm_fit_success"]
            row["qc_ecm_rmse"] = unified["ecm_rmse"]
            row["ecm_status"] = "COMPUTED" if unified["ecm_fit_success"] else "FIT_FAILED"
            ecm_row = {
                "spectrum_id": spectrum_id, "cell_id": meta.get("cell_id"),
                "best_model": best_model,
                **{f"randles_{k}": v for k, v in res_r.items()},
                **{f"twoarc_{k}": v for k, v in res_t.items()},
            }
        except Exception as exc:  # ECM failure -> NaN, not a fabricated success
            logger.debug("ECM failed for %s: %s", spectrum_id, exc)
            row["ecm_fit_success"] = False
            row["ecm_rmse"] = np.nan
            row["qc_ecm_success"] = False
            row["qc_ecm_rmse"] = np.nan
            row["ecm_status"] = "FIT_FAILED"
    else:
        row["qc_ecm_success"] = np.nan
        row["qc_ecm_rmse"] = np.nan
        row["ecm_status"] = "NOT_COMPUTED"

    row.update(qc)

    # assemble qc_flag
    flags = []
    if qc["qc_flag"] != "PASS":
        flags.append(qc["qc_flag"])
    if do_ecm and not row.get("ecm_fit_success", False) and len(freq) >= 5:
        flags.append("ECM_FAILED")
    if not np.isfinite(row["capacity_Ah"]):
        flags.append("MISSING_CAPACITY")
    row["qc_flag"] = "|".join(sorted(set(flags))) if flags else "PASS"

    # clean long rows
    clean = pd.DataFrame({
        "dataset": row["dataset"],
        "cell_id": row["cell_id"],
        "spectrum_id": spectrum_id,
        "cycle_number": row["cycle_number"],
        "aging_day": row["aging_day"],
        "soc": row["soc"],
        "eis_temperature": row["eis_temperature"],
        "aging_temperature": row["aging_temperature"],
        "frequency": freq,
        "Z_re": z_re,
        "Z_im": z_im,
        "Z_mag": [calc_zmag(a, b) for a, b in zip(z_re, z_im)],
        "phase": [calc_phase(a, b, degrees=True) for a, b in zip(z_re, z_im)],
        "capacity_Ah": row["capacity_Ah"],
        "SOH_calculated": row["SOH_calculated"],
        "SOH_official": row["SOH_official"],
        "target_soh": row["target_soh"],
        "soh_basis": row["soh_basis"],
        "source_file": row["source_file"],
    })

    return row, ecm_row, clean


# --------------------------------------------------------------------------- #
# Single-dataset pipeline
# --------------------------------------------------------------------------- #
def run_dataset(dataset: str, data_root: str | Path, output_dir: str | Path,
                do_ecm: bool = True, max_spectra: int | None = None) -> dict:
    """Load + process one dataset and write outputs.  Returns the summary dict."""
    from dataset_loader import LOADERS

    if dataset not in LOADERS:
        raise KeyError(f"Unknown dataset {dataset!r}. Known: {sorted(LOADERS)}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    loader = LOADERS[dataset]
    logger.info("Loading %s from %s", dataset, data_root)
    df_long = loader(data_root)

    # enforce unified columns
    for col in ["cell_id", "spectrum_id", "cycle_number", "aging_day", "soc",
                "eis_temperature", "aging_temperature", "frequency", "Z_re",
                "Z_im", "capacity_Ah", "SOH_calculated", "SOH_official",
                "soh_basis", "source_file"]:
        if col not in df_long.columns:
            df_long[col] = np.nan

    # drop rows without a valid spectrum id or impedance
    df_long = df_long.dropna(subset=["spectrum_id", "frequency"]).copy()

    feature_rows, ecm_rows, clean_parts = [], [], []
    grouped = df_long.groupby("spectrum_id", sort=True)
    for sid, group in grouped:
        if max_spectra is not None and len(feature_rows) >= max_spectra:
            break
        row, ecm_row, clean = _process_spectrum(sid, group, do_ecm)
        feature_rows.append(row)
        if ecm_row is not None:
            ecm_rows.append(ecm_row)
        clean_parts.append(clean)

    df_features = pd.DataFrame(feature_rows)
    df_clean = pd.concat(clean_parts, ignore_index=True) if clean_parts else pd.DataFrame()
    df_ecm = pd.DataFrame(ecm_rows) if ecm_rows else pd.DataFrame()

    # SOH_calculated fallback from capacity when the loader did not provide it
    if "SOH_calculated" in df_features.columns:
        soh = pd.to_numeric(df_features["SOH_calculated"], errors="coerce")
        cap = pd.to_numeric(df_features["capacity_Ah"], errors="coerce")
        if soh.notna().sum() == 0 and cap.notna().any():
            # per-cell reference = max observed capacity
            ref = df_features.groupby("cell_id")["capacity_Ah"].transform("max")
            df_features["SOH_calculated"] = cap / pd.to_numeric(ref, errors="coerce")

    summary = _summarize(df_clean, df_features, df_ecm, do_ecm, dataset)

    df_clean.to_csv(output_dir / "eis_clean_long.csv", index=False)
    df_features.to_csv(output_dir / "eis_features.csv", index=False)
    if len(df_ecm):
        df_ecm.to_csv(output_dir / "ecm_fit_results.csv", index=False)
    if "qc_flag" in df_features.columns:
        qc_cols = [c for c in ["spectrum_id", "cell_id", "cycle_number", "aging_day",
                               "soc", "eis_temperature", "qc_flag", "qc_n_freq",
                               "qc_duplicate_freq", "qc_ecm_success", "qc_ecm_rmse"]
                   if c in df_features.columns]
        df_features[qc_cols].to_csv(output_dir / "qc_report.csv", index=False)
    pd.DataFrame([summary]).to_csv(output_dir / "preprocessing_summary.csv", index=False)

    return summary


def _summarize(df_clean, df_features, df_ecm, do_ecm, dataset) -> dict:
    cap = pd.to_numeric(df_features["capacity_Ah"], errors="coerce") if "capacity_Ah" in df_features else pd.Series(dtype=float)
    soh = pd.to_numeric(df_features["SOH_calculated"], errors="coerce") if "SOH_calculated" in df_features else pd.Series(dtype=float)
    soh_off = pd.to_numeric(df_features["SOH_official"], errors="coerce") if "SOH_official" in df_features else pd.Series(dtype=float)
    s = {
        "dataset": dataset,
        "n_cells": int(df_features["cell_id"].nunique()) if "cell_id" in df_features else 0,
        "n_spectra": int(len(df_features)),
        "n_rows_long": int(len(df_clean)),
        "n_features": int(len(df_features.columns)),
        "soc_values": sorted(df_features["soc"].dropna().unique().tolist()) if "soc" in df_features else [],
        "eis_temperature_values": sorted(df_features["eis_temperature"].dropna().unique().tolist()) if "eis_temperature" in df_features else [],
        "capacity_range": (float(cap.min()), float(cap.max())) if cap.notna().any() else (np.nan, np.nan),
        "soh_range": (float(soh.min()), float(soh.max())) if soh.notna().any() else (np.nan, np.nan),
        "soh_official_range": (float(soh_off.min()), float(soh_off.max())) if soh_off.notna().any() else (np.nan, np.nan),
        "frequency_range": (float(df_clean["frequency"].min()), float(df_clean["frequency"].max())) if "frequency" in df_clean and df_clean["frequency"].notna().any() else (np.nan, np.nan),
        "median_n_freq_per_spectrum": float(df_features["qc_n_freq"].median()) if "qc_n_freq" in df_features else np.nan,
        "capacity_missing_count": int(cap.isna().sum()),
        "soh_missing_count": int(soh.isna().sum()),
        "soh_official_missing_count": int(soh_off.isna().sum()),
    }
    s["ecm_fit_success_rate"] = float(df_features["ecm_fit_success"].mean()) if (do_ecm and "ecm_fit_success" in df_features) else np.nan
    return s


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Unified multi-dataset EIS preprocessing")
    ap.add_argument("--dataset", default="stanford",
                    help="dataset id (stanford, zhang2020, denso, niri, kit, all)")
    ap.add_argument("--data-root", default=None, help="data root (overrides dataset_config)")
    ap.add_argument("--output-dir", default=None, help="output dir (default ./processed/<dataset>)")
    ap.add_argument("--no-ecm", action="store_true", help="skip ECM fitting")
    ap.add_argument("--max-spectra", type=int, default=None, help="limit spectra (testing)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    from dataset_config import DATASETS

    datasets = sorted(DATASETS) if args.dataset == "all" else [args.dataset]

    all_summaries = []
    for ds in datasets:
        cfg = DATASETS.get(ds, {})
        data_root = args.data_root or cfg.get("data_root")
        output_dir = args.output_dir or f"./processed/{ds}"

        print(f"\n{'='*60}\nProcessing dataset: {ds}\n  data_root: {data_root}\n  output: {output_dir}\n{'='*60}")
        try:
            summary = run_dataset(ds, data_root, output_dir,
                                  do_ecm=not args.no_ecm, max_spectra=args.max_spectra)
            all_summaries.append(summary)
            _print_summary(summary)
        except Exception as exc:
            print(f"\n[FAILED] {ds}: {type(exc).__name__}: {exc}")
            raise

    if all_summaries:
        pd.DataFrame(all_summaries).to_csv(f"processed/comparison_{args.dataset}.csv", index=False)
        print("\nSaved per-dataset comparison")


def _print_summary(s: dict) -> None:
    print("\nPREPROCESSING SUMMARY")
    for k, v in s.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()


