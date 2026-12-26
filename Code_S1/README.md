# Supplementary Code S1

Battery Health Estimation from Impedance Spectra across Five Datasets and Retrospective Knee Localization in Three Cells

## Reproduce the numerical analysis
Use Python 3.11.7 and a clean extraction with enough space for the fold caches. Install the packages with python -m pip install -r requirements.txt. The original computational environment was Windows with Anaconda. Numerical libraries and thread counts can affect the fitted trees. Keep the default XGBoost threading for the primary analysis. A separate single-thread sensitivity control is included.

Place these publicly sourced files under raw_datasets beside full.py or set EIS_RAW to the absolute parent of these five directories. Do not supply derived tables or old predictions.

- Stanford/Capacity_data and Stanford/EIS_data (preserve subfolders) https://doi.org/10.17605/OSF.IO/J2SN4
- Zhang2020/Capacity data.zip and Zhang2020/EIS data.zip https://doi.org/10.5281/zenodo.3633835
- Denso/data.csv https://github.com/NatLabRockies/battery_capacity_from_eis
- NiriWarwick/DIB_Data.zip https://doi.org/10.17632/mn9fb7xdx6.3
- KIT_228_cell/10.35097-1969.tar https://doi.org/10.35097/1969

Run python -B full.py in the unpacked directory. Use a new clean copy for each run. The script writes raw_manifest.csv, processed tables, logs, predictions, fold records and Batteries_Tables.zip. Logs are local and may contain personal paths. Do not upload those logs without redaction.

## Scope
The scripts reproduce numerical analyses and Tables S1–S7. They do not generate the manuscript, typeset figures, or redistribute experimental data. Use the original sources for data usage terms. Model selection and knee parameter checks are retrospective. The 80% threshold is an observation cutoff, not a forecasting endpoint. No code publishes to GitHub.

S1 uses the paired GPR input comparison, training mean and original tree-model protocol. S2 uses the fixed external splits. S3 separates truncation and refitting. S4 measures within-cell permutation effects. S5–S7 report grouped nested validation, paired knee detection and detector sensitivity. Common training partitions are fit once per candidate in the nested run. Equivalent training data may serve multiple disjoint test sets. See Supplement_README.md for column definitions.
