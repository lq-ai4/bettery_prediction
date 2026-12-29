# Battery Health Estimation from Impedance Spectra across Five Datasets and Exploratory Retrospective Knee Localization

[Download the R6 Python source code](https://github.com/lq-ai4/bettery_prediction/raw/refs/heads/main/Code_R6.zip)

This archive contains the code for cell-wise state-of-health estimation and retrospective knee localization. It supersedes the earlier Code_S1 directory. The manuscript and raw measurements are excluded.

## Reproduction

1. Extract the archive into a clean directory. Open Code_R6 and read START_HERE.md. Use Python 3.11.7 and install dependencies with `python -m pip install -r requirements.txt`.
2. Follow README.md inside the archive to obtain Stanford, Zhang2020, Denso, Niri/Warwick and KIT data. Set EIS_RAW to their absolute parent directory. Run `python -B reproduce.py` from Code_R6 and retain the intermediate files.
3. Follow Code_S2_README.md to download the [Leonardi dataset](https://doi.org/10.17632/g7ncmhrcrz.2) and run `python -B reproduce_s2.py "FULL_PATH_TO_ZIP"`.
4. Follow Code_S3/README.md for knee sensitivity and Code_S3/S9/README.md for cycle and temperature controls. Use the absolute Code_R6 directory as ROOT.

## KIT processing

The loader at `01_source_code/dataset_loader/loaders/load_kit.py` separates scans and matches each to a discharge from the same checkup. Selection uses cell, checkup, temperature stage and state of charge. The audit script `check_kit.py` checks the reconstructed sample counts. The included historical_screen_ids.csv contains screening identifiers and counts, without measurement traces.

## Archive verification

SHA-256 of Code_R6.zip

    212d6bf4621a83bd71e57a2b278aa55b1b05e598bf52d18b504b4fd524a2883f

## Author

Qian Li, School of Materials Science and Engineering, Zhengzhou University, Zhengzhou 450001, China.
