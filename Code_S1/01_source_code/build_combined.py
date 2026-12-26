"""Build ``processed/combined_eis_features.csv`` from per-dataset feature tables.

Concatenates the ``eis_features.csv`` of every successfully processed dataset,
adds a unified modelling target ``target_soh`` and an ``ecm_status`` flag, and
writes ``processed/dataset_comparison.csv`` (one row per dataset with real
statistics).  Only datasets whose feature table exists are included; no values
are fabricated.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from dataset_config import DATASETS

DATASET_DIRS = {
    "stanford": "processed/stanford",
    "zhang2020": "processed/zhang2020",
    "denso": "processed/denso",
    "niri": "processed/niri",
    "kit": "processed/kit",
}

DIRECT_PREFIXES = ("stat_", "nyq_", "band_", "f_")


def _add_target_soh(df: pd.DataFrame) -> pd.DataFrame:
    if "target_soh" in df.columns:
        return df
    soh_calc = pd.to_numeric(df["SOH_calculated"], errors="coerce")
    soh_off = pd.to_numeric(df["SOH_official"], errors="coerce")
    df["target_soh"] = soh_calc.where(soh_calc.notna(), soh_off)
    return df


def _add_ecm_status(df: pd.DataFrame) -> pd.DataFrame:
    if "ecm_status" in df.columns:
        return df
    if "ecm_fit_success" in df.columns:
        s = pd.to_numeric(df["ecm_fit_success"], errors="coerce")
        df["ecm_status"] = np.where(s == 1, "COMPUTED",
                                    np.where(s == 0, "FIT_FAILED", "NOT_COMPUTED"))
    else:
        df["ecm_status"] = "NOT_COMPUTED"
    return df


def _missing_rate(df: pd.DataFrame, prefixes: tuple) -> float:
    cols = [c for c in df.columns if c.startswith(prefixes)]
    if not cols:
        return np.nan
    return float(df[cols].isna().mean().mean())


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    comparison = []
    for ds, rel in DATASET_DIRS.items():
        p = Path(rel) / "eis_features.csv"
        if not p.exists():
            comparison.append({"dataset": ds, "status": "PENDING_DATA" if ds == "kit" else "MISSING"})
            continue
        df = pd.read_csv(p, low_memory=False)
        df["dataset"] = ds
        df = _add_target_soh(df)
        df = _add_ecm_status(df)
        frames.append(df)

        tsoh = pd.to_numeric(df["target_soh"], errors="coerce")
        freq_min = freq_max = np.nan
        summary_path = Path(rel) / "preprocessing_summary.csv"
        if summary_path.exists():
            s = pd.read_csv(summary_path).iloc[0]
            fr = s.get("frequency_range", "(nan, nan)")
        else:
            fr = "(nan, nan)"

        comparison.append({
            "dataset": ds,
            "status": "OK",
            "n_cells": int(df["cell_id"].nunique()),
            "n_spectra": int(len(df)),
            "n_features": int(len(df.columns)),
            "valid_soh": int(tsoh.notna().sum()),
            "soh_min": float(tsoh.min()) if tsoh.notna().any() else np.nan,
            "soh_max": float(tsoh.max()) if tsoh.notna().any() else np.nan,
            "soh_basis": df["soh_basis"].dropna().unique().tolist() if "soh_basis" in df else [],
            "direct_feature_missing_rate": _missing_rate(df, DIRECT_PREFIXES),
            "frequency_range": fr,
            "soc_values": sorted(df["soc"].dropna().unique().tolist()) if "soc" in df else [],
            "temp_values": sorted(df["eis_temperature"].dropna().unique().tolist()) if "eis_temperature" in df else [],
            "ecm_status": df["ecm_status"].value_counts().to_dict(),
        })

    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    comp_df = pd.DataFrame(comparison)
    return combined, comp_df


def common_features(combined: pd.DataFrame) -> list[str]:
    """Return the direct-EIS feature columns with non-NaN values in every dataset."""
    cols = [c for c in combined.columns if c.startswith(DIRECT_PREFIXES)]
    common = []
    for c in cols:
        # feature is common if it has at least one non-NaN value in every dataset
        grp = combined.groupby("dataset")[c].apply(lambda s: s.notna().any())
        if grp.all():
            common.append(c)
    return common


def main() -> None:
    out = Path("processed")
    out.mkdir(parents=True, exist_ok=True)
    combined, comp = build()
    if not combined.empty:
        combined.to_csv(out / "combined_eis_features.csv", index=False)
        print(f"combined_eis_features.csv: {combined.shape}")
        print(f"  datasets: {combined['dataset'].unique().tolist()}")
        print(f"  total spectra: {len(combined)}")

    comp.to_csv(out / "dataset_comparison.csv", index=False)
    print("\ndataset_comparison.csv:")
    print(comp.to_string(index=False))

    if not combined.empty:
        common = common_features(combined)
        print(f"\nCommon direct-EIS features (non-NaN in all datasets): {len(common)}")
        by_prefix = {}
        for c in common:
            p = c.split("_")[0]
            by_prefix[p] = by_prefix.get(p, 0) + 1
        print("  by prefix:", by_prefix)


if __name__ == "__main__":
    main()
