# Battery Capacity Prediction from EIS

Predicts battery capacity from Electrochemical Impedance Spectroscopy (EIS) data using an Equivalent Circuit Model (ECM) approach.

**Pipeline:** EIS Data → ECM Parameters → Feature Engineering → Gaussian Process Regression → Capacity Prediction

---

## Directory Structure

```
battery_prediction_v2/
├── data/
│   ├── train.csv                       # EIS training data (469 samples × 276 features)
│   ├── test.csv                        # EIS test data
│   └── DensoData_EIS_parameters.csv    # Pre-computed ECM parameters (402 samples)
├── src/
│   ├── ecm_capacity_predictor.py       # Main prediction pipeline (run this first)
│   ├── ecm_fitter.py                   # Re-fit ECM parameters from raw EIS data
│   └── ecm_diagnosis.py                # Data quality diagnostics
├── outputs/                            # All generated plots and CSVs
├── requirements.txt
└── README.md
```

---

## Quick Start

All scripts are run from the **project root**:

```bash
# Step 1 (optional): Check data quality
python src/ecm_diagnosis.py

# Step 2 (optional): Re-fit ECM parameters with higher quality
#   Requires: pip install impedance
#   Output:   outputs/ecm_parameters_high_quality.csv
python src/ecm_fitter.py

# Step 3: Run the main capacity prediction pipeline
#   Uses outputs/ecm_parameters_high_quality.csv if it exists,
#   otherwise falls back to data/DensoData_EIS_parameters.csv
python src/ecm_capacity_predictor.py
```

---

## Dependencies

```bash
pip install numpy pandas scikit-learn matplotlib scipy
pip install impedance   # Only needed for ecm_fitter.py
pip install tqdm        # Optional progress bars
```

Or install everything:

```bash
pip install -r requirements.txt
```

---

## ECM Circuit

`L0 - R0 - p(R1,C1) - p(R2,C2) - Wo2 - C3`

| Parameter | Physical Meaning |
|-----------|-----------------|
| R0 | Ohmic resistance (electrolyte + separator) |
| R1, C1 | SEI layer impedance |
| R2, C2 | Charge-transfer at electrode-electrolyte interface |
| Wo2 | Warburg diffusion element |
| C3 | Low-frequency capacitance (lithium intercalation) |

---

## Data Notes

- `train.csv` / `test.csv`: col 0 = capacity target (`q`), cols 1–70 = Zreal, 71–140 = Zimag, 141–210 = Zmag, 211–276 = Zphase, across 63 frequencies (1 Hz – 32 kHz)
- Pre-computed ECM parameters (402 rows) vs EIS data (469 rows) — alignment is handled automatically via `sample_idx` in the high-quality output
- All outputs (PNG plots, CSV summaries) are saved to `outputs/`
