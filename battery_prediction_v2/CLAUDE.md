# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Battery capacity prediction from Electrochemical Impedance Spectroscopy (EIS) data using an Equivalent Circuit Model (ECM) approach. The pipeline: **EIS Data → ECM Parameters → Feature Engineering → Gaussian Process Regression → Capacity Prediction**.

## Running the Scripts

All scripts are run from the **project root**:

```bash
# Run data quality diagnostics
python src/ecm_diagnosis.py

# Re-fit ECM parameters with higher quality (requires `impedance` library)
# Output: outputs/ecm_parameters_high_quality.csv
python src/ecm_fitter.py

# Run the main capacity prediction pipeline
python src/ecm_capacity_predictor.py
```

## Dependencies

```bash
pip install numpy pandas scikit-learn matplotlib
pip install impedance  # Only needed for ecm_fitter.py
pip install tqdm       # Optional progress bars
```

## Architecture

### ECM Role

ECM is an **optional feature source**, not the backbone. `ecm_capacity_predictor.py` runs six experiment modes and reports which feature combination works best. The prediction model (GPR/RF/GB/SVR) is the same across all modes.

### Data Flow

```
train.csv (n_train samples) ──────────────────────────┐
                                                       ▼
                                              EIS_only experiment
                                              (all n_train samples)

train.csv + ECM params file ──alignment──► ECM experiments
  (402–469 ECM-aligned samples)             (ECM_only, ECM+EIS, ...)

test.csv ──────────────────────────────── holdout only (never in CV)
```

### Six Experiment Modes (`src/ecm_capacity_predictor.py`)

| # | Name | Feature source | Notes |
|---|------|---------------|-------|
| 1 | ECM_only | ECM params + derived | baseline |
| 2 | EIS_only | EIS PCA (10 PC) | uses all n_train samples |
| 3 | ECM+EIS | ECM params + EIS PCA | combined |
| 4 | ECM_HQ_only | ECM params, quality=='good' | requires HQ ECM file |
| 5 | ECM_HQ+LQ | ECM params, good+low | requires HQ ECM file |
| 6 | ECM+residual_pct | ECM params + residual_percent | requires HQ ECM file |

### Key Classes

- **`ECMFeatureBuilder`** — ECM params → features; includes physical validity check (R0>1e-6, R1/R2>1e-12); correlation-based feature selection; StandardScaler
- **`EISFeatureBuilder`** — raw EIS (276 cols) → StandardScaler → PCA (10 components)
- Both builders follow `fit/transform/fit_transform` protocol; `fit()` called only on fold-train data

### ECM Circuit

`L0 - R0 - p(R1,C1) - p(R2,C2) - Wo2 - C3`

| Parameter | Physical meaning |
|-----------|-----------------|
| R0 | Ohmic resistance (electrolyte + separator) |
| R1, C1 | SEI layer impedance |
| R2, C2 | Charge-transfer at electrode-electrolyte interface |
| Wo | Warburg diffusion element |
| C3 | Low-frequency capacitance (lithium intercalation) |

### High-Quality Fitter (`src/ecm_fitter.py`)

`HighQualityECMFitter` runs multi-initialization optimization (5 starting points) and classifies each fit as `'good'`, `'low'`, or `'failed'` based on residual percentage. Outputs `outputs/ecm_parameters_high_quality.csv`.

## Data Notes

- `train.csv` / `test.csv` column layout: col 0 = `q` (capacity target), cols 1–70 = Zreal, 71–140 = Zimag, 141–210 = Zmag, 211–276 = Zphz across 63 frequencies (1 Hz – 32 kHz)
- The pre-computed ECM parameters file has 402 rows while EIS data has 469 — sample alignment must be validated before training
- All scripts use `__file__`-based path resolution; run from any directory without path issues
- All outputs (plots, CSVs) are written to `outputs/`
