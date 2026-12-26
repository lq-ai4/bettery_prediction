# Battery Health Estimation from Impedance Spectra across Five Datasets and Retrospective Knee Localization in Three Cells

## Overview

This repository provides the supplementary code for a study
of lithium-ion battery state-of-health (SOH) estimation using
electrochemical impedance spectroscopy (EIS) and retrospective
degradation knee localization.

The study includes five publicly available datasets,
covering 318 cells and 23,524 impedance spectra, of which
21,877 have valid SOH labels.

## Reproduction

The complete reproduction package is available in
[Code_S1](./Code_S1).

Please refer to the instructions in
[Code_S1/README.md](./Code_S1/README.md)
for environment setup, dataset preparation, and execution.

## Methods

- Extraction of 96 impedance-based features
- Gaussian process regression (GPR)
- Extreme gradient boosting (XGBoost)
- Light gradient boosting machine (LightGBM)
- Leave-one-cell-out cross-validation
- Nested grouped cross-validation
- Retrospective knee localization
- Sensitivity analysis

## Datasets

- Stanford
- Zhang2020
- Denso
- Niri/Warwick
- KIT

## Reproducibility

The numerical analysis was reproduced from the original
datasets using the complete analysis pipeline.

All seven supplementary tables (S1-S7) were regenerated
and verified against the reference results.

## Repository Structure

| Directory | Description |
|---|---|
| Code_S1 | Reproduction package for the manuscript |
| battery_prediction_v2 | Earlier development scripts |
| eis_regression_pipeline | Earlier regression experiments |
| eis_results | Historical analysis results |

Only Code_S1 is required to reproduce the manuscript results.

## Data Availability

The original datasets are available from their respective
public repositories. Data source links are provided in
Code_S1/README.md.

## Author

Qian Li

School of Materials Science and Engineering,
Zhengzhou University, Zhengzhou 450001, China.
