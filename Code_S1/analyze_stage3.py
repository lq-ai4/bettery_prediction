"""Stage 3 analysis: metrics, comparison, per-cell, bootstrap."""

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

S3 = __import__('pathlib').Path(__file__).resolve().parent
V2 = __import__('pathlib').Path(__file__).resolve().parent

DATASETS = ["stanford", "zhang2020", "denso", "niri", "kit"]


def met(yt, yp):
    return {"r2": r2_score(yt, yp), "mae": mean_absolute_error(yt, yp),
            "rmse": float(np.sqrt(mean_squared_error(yt, yp)))}


def main():
    m0 = pd.read_csv(S3 / "05_mean_baseline/mean_baseline_predictions.csv")
    m1 = pd.read_csv(S3 / "06_raw_gpr/gpr_raw_predictions.csv")
    m2 = pd.read_csv(S3 / "07_engineered_gpr/gpr_engineered_predictions.csv")
    bp = pd.read_csv(V2 / "results/multidataset_baseline/baseline_predictions.csv")

    rows, cell_rows = [], []
    for ds in DATASETS:
        a = m0[m0.dataset == ds]
        b = m1[m1.cell_id.isin(a.cell_id)]  # same test set
        c = m2[m2.cell_id.isin(a.cell_id)]
        # M3/M4 from baseline (filter to same test cells)
        xgb = bp[(bp.dataset == ds) & (bp.model == "XGBoost")]
        lgb = bp[(bp.dataset == ds) & (bp.model == "LightGBM")]
        ma, mb, mc = met(a.y_true, a.y_pred), met(b.y_true, b.y_pred), met(c.y_true, c.y_pred)
        mx = met(xgb.y_true, xgb.y_pred)
        ml = met(lgb.y_true, lgb.y_pred)
        rows.append({"dataset": ds, "model": "Mean", **ma})
        rows.append({"dataset": ds, "model": "Raw_GPR", **mb})
        rows.append({"dataset": ds, "model": "Engineered_GPR", **mc})
        rows.append({"dataset": ds, "model": "XGBoost", **mx})
        rows.append({"dataset": ds, "model": "LightGBM", **ml})
        # per-cell paired
        for cell in a.cell_id.unique():
            ba = a[a.cell_id == cell]; bb = b[b.cell_id == cell]; cc = c[c.cell_id == cell]
            cell_rows.append({"dataset": ds, "cell_id": cell,
                              "mae_raw": mean_absolute_error(bb.y_true, bb.y_pred),
                              "mae_eng": mean_absolute_error(cc.y_true, cc.y_pred),
                              "delta_mae": mean_absolute_error(cc.y_true, cc.y_pred) - mean_absolute_error(bb.y_true, bb.y_pred)})

    main = pd.DataFrame(rows)
    main.to_csv(S3 / "09_metrics/main_baseline_metrics.csv", index=False)

    # improvement vs mean
    imp = []
    for ds in DATASETS:
        sub = main[main.dataset == ds]
        mm = sub[sub.model == "Mean"].iloc[0]
        for model in ["Raw_GPR", "Engineered_GPR", "XGBoost", "LightGBM"]:
            s = sub[sub.model == model].iloc[0]
            imp.append({"dataset": ds, "model": model,
                        "mae_improvement_vs_mean_pct": (mm.mae - s.mae) / mm.mae * 100,
                        "rmse_improvement_vs_mean_pct": (mm.rmse - s.rmse) / mm.rmse * 100})
    pd.DataFrame(imp).to_csv(S3 / "09_metrics/improvement_vs_mean.csv", index=False)

    # raw vs engineered GPR
    rv = []
    for ds in DATASETS:
        sub = main[main.dataset == ds]
        raw = sub[sub.model == "Raw_GPR"].iloc[0]
        eng = sub[sub.model == "Engineered_GPR"].iloc[0]
        rv.append({"dataset": ds, "raw_mae": raw.mae, "eng_mae": eng.mae,
                   "mae_improvement_pct": (raw.mae - eng.mae) / raw.mae * 100,
                   "rmse_improvement_pct": (raw.rmse - eng.rmse) / raw.rmse * 100,
                   "delta_r2": eng.r2 - raw.r2,
                   "raw_r2": raw.r2, "eng_r2": eng.r2})
    pd.DataFrame(rv).to_csv(S3 / "09_metrics/raw_vs_engineered_gpr.csv", index=False)

    # per-cell paired summary
    cd = pd.DataFrame(cell_rows)
    cd.to_csv(S3 / "09_metrics/raw_vs_engineered_cell_paired.csv", index=False)
    summary = []
    for ds in DATASETS:
        sub = cd[cd.dataset == ds]
        improved = int((sub.delta_mae < 0).sum())
        worse = int((sub.delta_mae > 0).sum())
        equal = int((sub.delta_mae == 0).sum())
        summary.append({"dataset": ds, "n_cells": len(sub), "n_improved": improved,
                        "n_worse": worse, "n_equal": equal,
                        "improved_frac": improved / len(sub),
                        "median_delta_mae": float(sub.delta_mae.median())})
    pd.DataFrame(summary).to_csv(S3 / "09_metrics/raw_vs_engineered_cell_summary.csv", index=False)

    # bootstrap (per-cell resampling, 10000 iters)
    boot_rows = []
    rng = np.random.default_rng(42)
    for ds in DATASETS:
        sub = cd[cd.dataset == ds]
        deltas = sub.delta_mae.to_numpy()
        n = len(deltas)
        samples = []
        for _ in range(10000):
            idx = rng.integers(0, n, n)
            samples.append(np.mean(deltas[idx]))
        samples = np.array(samples)
        boot_rows.append({"dataset": ds, "mean_delta_mae": float(np.mean(deltas)),
                          "bootstrap_ci_low": float(np.percentile(samples, 2.5)),
                          "bootstrap_ci_high": float(np.percentile(samples, 97.5))})
    pd.DataFrame(boot_rows).to_csv(S3 / "10_statistical_analysis/raw_vs_engineered_bootstrap.csv", index=False)

    print(main.round(4).to_string(index=False))
    print("\nraw vs engineered:")
    print(pd.DataFrame(rv).round(4).to_string(index=False))
    print("\nper-cell summary:")
    print(pd.DataFrame(summary).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
