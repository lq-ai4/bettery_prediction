"""Multi-dataset SOH baseline: GPR / XGBoost / LightGBM with Leave-One-Cell-Out.

Uses the 96 common direct EIS features (``stat_`` + ``nyq_`` + ``band_``) and the
verified ``target_soh`` label from ``processed/combined_eis_features.csv``.
Each dataset is evaluated **independently** (within-dataset, cross-cell), no
cross-dataset training.

GPR is O(n^3): for large datasets (Zhang 2020, ~18k training points/fold) the
training set is subsampled **per cell group** to ``GPR_MAX_TRAIN_POINTS``.  This
is recorded explicitly (``gpr_note`` / ``n_train_used``); the full tree-model
results are never subsampled.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

RANDOM_STATE = 42
GPR_MAX_TRAIN_POINTS = 1500

FEATURE_PREFIXES = ("stat_", "nyq_", "band_")
LABEL = "target_soh"
GROUP = "cell_id"

MODELS = ["GPR", "XGBoost", "LightGBM"]


def _make_gpr() -> Pipeline:
    kernel = ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=1.0)
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=False)),
        ("scaler", StandardScaler()),
        ("gpr", GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                         n_restarts_optimizer=0, random_state=RANDOM_STATE)),
    ])


def _make_xgb() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=False)),
        ("xgb", XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8,
                             objective="reg:squarederror", random_state=RANDOM_STATE,
                             n_jobs=-1, verbosity=0)),
    ])


def _make_lgbm() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=False)),
        ("lgbm", LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=7,
                               max_depth=4, min_child_samples=5, verbosity=-1,
                               random_state=RANDOM_STATE, n_jobs=1)),
    ])


FACTORIES = {"GPR": _make_gpr, "XGBoost": _make_xgb, "LightGBM": _make_lgbm}


def _subsample_by_cell(X, y, groups, max_points, rng):
    """Subsample training points stratified by cell, keeping every cell."""
    if len(X) <= max_points:
        return X, y, np.arange(len(X))
    cells = np.unique(groups)
    per_cell = max(1, max_points // len(cells))
    idx = []
    for c in cells:
        ci = np.where(groups == c)[0]
        if len(ci) <= per_cell:
            idx.append(ci)
        else:
            idx.append(rng.choice(ci, size=per_cell, replace=False))
    idx = np.concatenate(idx)
    # if still over budget (rounding), trim randomly
    if len(idx) > max_points:
        idx = rng.choice(idx, size=max_points, replace=False)
    return X[idx], y[idx], idx


def evaluate_dataset(dataset, df, features, rng) -> dict:
    sub = df[df["dataset"] == dataset].dropna(subset=[LABEL]).copy()
    X = sub[features].to_numpy(dtype=float)
    y = sub[LABEL].to_numpy(dtype=float)
    groups = sub[GROUP].to_numpy()

    logo = LeaveOneGroupOut()
    folds = list(logo.split(X, y, groups))

    results = {}
    for model in MODELS:
        y_true_all, y_pred_all = [], []
        fold_rows = []
        pred_rows = []
        n_train_used_list = []
        from joblib import Parallel, delayed
        tasks=[]
        for fold_i, (train_idx, test_idx) in enumerate(folds):
            X_tr, y_tr = X[train_idx], y[train_idx]
            X_te, y_te = X[test_idx], y[test_idx]
            test_cell = groups[test_idx][0]
            if model == "GPR":
                print(f"  GPR fold {fold_i+1}/{len(folds)} (test cell {test_cell}, train {len(X_tr)})", flush=True)

            note = ""
            if model == "GPR" and len(X_tr) > GPR_MAX_TRAIN_POINTS:
                X_tr, y_tr, _ = _subsample_by_cell(X_tr, y_tr, groups[train_idx],
                                                   GPR_MAX_TRAIN_POINTS, rng)
                note = f"subsampled_to_{GPR_MAX_TRAIN_POINTS}"

            tasks.append((X_tr,y_tr,X_te,y_te,test_cell,test_idx,note))
        def single(X_tr,y_tr,X_te,*unused):
            pipe = FACTORIES[model]()
            if model == 'LightGBM' and dataset == 'zhang2020':
                pipe.set_params(lgbm__n_jobs=-1)
            pipe.fit(X_tr, y_tr)
            pred = pipe.predict(X_te)
            return pred
        for (X_tr,y_tr,X_te,y_te,test_cell,test_idx,note),pred in zip(tasks,Parallel(n_jobs=3 if model=='GPR' else 1,prefer='threads')(delayed(single)(*t) for t in tasks)):
            n_train_used_list.append(len(X_tr))

            m = {
                "dataset": dataset, "model": model, "test_cell": test_cell,
                "n_test_samples": len(test_idx),
                "R2": r2_score(y_te, pred) if len(y_te) >= 2 else np.nan,
                "MAE": mean_absolute_error(y_te, pred),
                "RMSE": float(np.sqrt(mean_squared_error(y_te, pred))),
                "n_train_used": len(X_tr),
                "subsampled": note,
            }
            fold_rows.append(m)

            meta = sub.iloc[test_idx]
            for j in range(len(test_idx)):
                pred_rows.append({
                    "dataset": dataset, "cell_id": test_cell,
                    "spectrum_id": meta["spectrum_id"].iloc[j],
                    "model": model, "y_true": float(y_te[j]), "y_pred": float(pred[j]),
                    "fold": test_cell,
                })

            y_true_all.extend(float(v) for v in y_te)
            y_pred_all.extend(float(v) for v in pred)

        y_true_all = np.asarray(y_true_all)
        y_pred_all = np.asarray(y_pred_all)
        results[model] = {
            "overall": {
                "R2": float(r2_score(y_true_all, y_pred_all)),
                "MAE": float(mean_absolute_error(y_true_all, y_pred_all)),
                "RMSE": float(np.sqrt(mean_squared_error(y_true_all, y_pred_all))),
            },
            "fold_rows": fold_rows,
            "pred_rows": pred_rows,
            "y_true": y_true_all,
            "y_pred": y_pred_all,
            "n_train_used_max": int(max(n_train_used_list)),
            "subsampled": any(r["subsampled"] for r in fold_rows),
        }

    return results, sub


def main() -> None:
    out_dir = Path("results/multidataset_baseline")
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(RANDOM_STATE)
    df = pd.read_csv("processed/combined_eis_features.csv", low_memory=False)
    features = [c for c in df.columns if c.startswith(FEATURE_PREFIXES)]
    print(f"Using {len(features)} common direct EIS features")

    summary_rows = []
    all_fold_rows = []
    all_pred_rows = []
    per_model = {m: {"R2": [], "MAE": []} for m in MODELS}

    for dataset in ["stanford", "zhang2020", "denso", "niri", "kit"]:
        print(f"\n{'='*60}\nDataset: {dataset}\n{'='*60}", flush=True)
        results, sub = evaluate_dataset(dataset, df, features, rng)

        row = {
            "dataset": dataset,
            "n_cells": int(sub[GROUP].nunique()),
            "n_samples": int(len(sub)),
            "n_features": len(features),
        }
        for m in MODELS:
            o = results[m]["overall"]
            row[f"{m}_R2"] = o["R2"]
            row[f"{m}_MAE"] = o["MAE"]
            row[f"{m}_RMSE"] = o["RMSE"]
            per_model[m]["R2"].append(o["R2"])
            per_model[m]["MAE"].append(o["MAE"])
            subs = results[m]["subsampled"]
            if subs:
                row[f"{m}_note"] = f"GPR subsampled (max {results[m]['n_train_used_max']}/fold)"
        summary_rows.append(row)

        for m in MODELS:
            all_fold_rows.extend(results[m]["fold_rows"])
            all_pred_rows.extend(results[m]["pred_rows"])

        print(f"  {'model':<10} {'R2':>8} {'MAE':>8} {'RMSE':>8}")
        for m in MODELS:
            o = results[m]["overall"]
            print(f"  {m:<10} {o['R2']:>8.4f} {o['MAE']:>8.4f} {o['RMSE']:>8.4f}")

    df_summary = pd.DataFrame(summary_rows)
    df_fold = pd.DataFrame(all_fold_rows)
    df_pred = pd.DataFrame(all_pred_rows)

    df_summary.to_csv(out_dir / "baseline_results.csv", index=False)
    df_fold.to_csv(out_dir / "baseline_fold_results.csv", index=False)
    df_pred.to_csv(out_dir / "baseline_predictions.csv", index=False)

    # ---- comparison plot ----
    datasets = [r["dataset"] for r in summary_rows]
    x = np.arange(len(datasets))
    width = 0.25
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, metric, title in ((axes[0], "R2", "R2"),
                              (axes[1], "MAE", "MAE (SOH fraction)"),
                              (axes[2], "RMSE", "RMSE (SOH fraction)")):
        for i, m in enumerate(MODELS):
            vals = [r[f"{m}_{metric}"] for r in summary_rows]
            ax.bar(x + (i - 1) * width, vals, width, label=m)
        ax.set_xticks(x)
        ax.set_xticklabels(datasets, rotation=20, ha="right")
        ax.set_title(title)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "baseline_model_comparison.png", dpi=300)
    plt.close(fig)

    print("\nSaved:")
    print(f"  {out_dir / 'baseline_results.csv'}")
    print(f"  {out_dir / 'baseline_fold_results.csv'}")
    print(f"  {out_dir / 'baseline_predictions.csv'}")
    print(f"  {fig_dir / 'baseline_model_comparison.png'}")
    print("\nSummary table:")
    print(df_summary.to_string(index=False))


if __name__ == "__main__":
    main()

