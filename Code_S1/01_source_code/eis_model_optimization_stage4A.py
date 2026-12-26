"""Stage 4A: Zhang2020 GPR / XGBoost / LightGBM feature-optimization experiments.

Trains the three models on the fixed state-I measurement under four feature
schemes (B0 original OOF / B1 raw 96 / B2 raw+delta / B3 raw+delta+relative),
evaluates SOH prediction and re-runs the Stage-2 knee detection.  Reuses the
existing model configs and knee-detection functions.  No hyper-parameter search,
no deep models, no figures.
"""

from __future__ import annotations

import json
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

import eis_model_optimization_stage4A_config as cfg

import zhang2020_knee as zk
import zhang2020_knee_config as kcfg
from eda_visualization.knee_point_detection import detect_knee_point_bacon_watts

from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

OUT = Path(cfg.DEFAULT_OUTPUT_DIR)
OUT.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Model factories (reuse Stage-2 config)
# --------------------------------------------------------------------------- #
def _gpr():
    kernel = ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=1.0)
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=False)),
        ("scaler", StandardScaler()),
        ("gpr", GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                         n_restarts_optimizer=0, random_state=cfg.RANDOM_STATE)),
    ])


def _xgb():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=False)),
        ("xgb", XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8,
                             objective="reg:squarederror", random_state=cfg.RANDOM_STATE,
                             n_jobs=-1, verbosity=0)),
    ])


def _lgbm():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=False)),
        ("lgbm", LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=7,
                               max_depth=4, min_child_samples=5, verbosity=-1,
                               random_state=cfg.RANDOM_STATE, n_jobs=1)),
    ])


FACTORIES = {"GPR": _gpr, "XGBoost": _xgb, "LightGBM": _lgbm}


# --------------------------------------------------------------------------- #
# Task 1: state I dataset
# --------------------------------------------------------------------------- #
def load_state_I():
    df = pd.read_csv(cfg.EIS_FEATURES_FILE, low_memory=False)
    df["state"] = df["spectrum_id"].astype(str).str.extract(r"_state([IVX]+)_")
    df["eis_cycle"] = df["spectrum_id"].astype(str).str.extract(r"_c(\d+)$").astype(float)
    df["capacity_cycle"] = df["eis_cycle"] - cfg.EIS_TO_CAPACITY_OFFSET
    si = df[df["state"] == cfg.STATE].copy()
    si = si.dropna(subset=[cfg.LABEL])
    return si


def build_state_I_summary(si):
    rows = []
    for cell in sorted(si["cell_id"].unique()):
        sub = si[si["cell_id"] == cell].sort_values("capacity_cycle")
        rows.append({
            "cell_id": cell,
            "temperature": sub["eis_temperature"].iloc[0] if "eis_temperature" in sub else np.nan,
            "n_spectra": len(sub),
            "cycle_min": sub["capacity_cycle"].min(),
            "cycle_max": sub["capacity_cycle"].max(),
            "soh_min": sub[cfg.LABEL].min(),
            "soh_max": sub[cfg.LABEL].max(),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Task 2: enhanced features
# --------------------------------------------------------------------------- #
def build_enhanced(si, features):
    """Return (df, feat_cols) with raw + delta + relative feature columns."""
    si = si.sort_values(["cell_id", "capacity_cycle"]).reset_index(drop=True)
    raw = si[features].to_numpy(dtype=float)
    delta = np.full_like(raw, np.nan)
    rel = np.full_like(raw, np.nan)

    for cell in si["cell_id"].unique():
        idx = si.index[si["cell_id"] == cell].to_numpy()
        ref = raw[idx[0]] if len(idx) else np.zeros_like(raw[0])
        d = raw[idx] - ref
        delta[idx] = d
        denom = np.abs(ref)
        safe = denom > cfg.REL_DENOM_MIN
        r = np.full_like(d, np.nan)
        r[:, safe] = d[:, safe] / denom[safe]
        rel[idx] = r

    df = si.copy()
    delta_cols = [f"delta_{c}" for c in features]
    rel_cols = [f"rel_{c}" for c in features]
    for j, c in enumerate(delta_cols):
        df[c] = delta[:, j]
    for j, c in enumerate(rel_cols):
        df[c] = rel[:, j]
    return df, delta_cols, rel_cols


# --------------------------------------------------------------------------- #
# Task 3 & 4: LOCO training
# --------------------------------------------------------------------------- #
def _subsample(X, y, groups, max_points, rng):
    if len(X) <= max_points:
        return X, y
    cells = np.unique(groups)
    per = max(1, max_points // len(cells))
    idx = []
    for c in cells:
        ci = np.where(groups == c)[0]
        idx.append(ci if len(ci) <= per else rng.choice(ci, size=per, replace=False))
    idx = np.concatenate(idx)
    if len(idx) > max_points:
        idx = rng.choice(idx, size=max_points, replace=False)
    return X[idx], y[idx]


def run_loco(df, feat_cols, model, rng):
    X = df[feat_cols].to_numpy(dtype=float)
    y = df[cfg.LABEL].to_numpy(dtype=float)
    groups = df["cell_id"].to_numpy()
    logo = LeaveOneGroupOut()
    pred_rows, fold_rows = [], []
    for tr, te in logo.split(X, y, groups):
        Xtr, ytr = X[tr], y[tr]
        if model == "GPR":
            Xtr, ytr = _subsample(Xtr, ytr, groups[tr], cfg.GPR_MAX_TRAIN_POINTS, rng)
        pipe = FACTORIES[model]()
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(X[te])
        te_idx = df.index[te]
        cell = groups[te][0]
        for j, ii in enumerate(te_idx):
            pred_rows.append({"cell_id": cell, "spectrum_id": df.loc[ii, "spectrum_id"],
                              "capacity_cycle": df.loc[ii, "capacity_cycle"],
                              "soh_true": y[te][j], "soh_pred": pred[j]})
        fold_rows.append({"cell_id": cell, "n_test": len(te), "n_train": len(Xtr)})
    return pd.DataFrame(pred_rows), pd.DataFrame(fold_rows)


# --------------------------------------------------------------------------- #
# Task 5: evaluation
# --------------------------------------------------------------------------- #
def overall_metrics(pred):
    yt, yp = pred["soh_true"].to_numpy(), pred["soh_pred"].to_numpy()
    return {"r2": r2_score(yt, yp), "mae": mean_absolute_error(yt, yp),
            "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
            "mean_signed": float(np.mean(yp - yt)), "max_ae": float(np.max(np.abs(yp - yt)))}


def cell_metrics(pred):
    rows = []
    for (cell,), g in pred.groupby(["cell_id"]):
        yt, yp = g["soh_true"].to_numpy(), g["soh_pred"].to_numpy()
        signed = yp - yt
        low = yt < cfg.EOL_SOH
        rows.append({
            "cell_id": cell, "n": len(g),
            "soh_true_min": yt.min(), "soh_true_max": yt.max(),
            "soh_pred_min": yp.min(), "soh_pred_max": yp.max(),
            "mae": mean_absolute_error(yt, yp), "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
            "mean_signed": float(np.mean(signed)),
            "low_soh_mae": float(np.mean(np.abs(signed[low]))) if low.any() else np.nan,
            "low_soh_mean_signed": float(np.mean(signed[low])) if low.any() else np.nan,
        })
    return pd.DataFrame(rows)


def trajectory_diagnostics(pred):
    rows = []
    for (cell,), g in pred.groupby(["cell_id"]):
        g = g.sort_values("capacity_cycle")
        yt, yp = g["soh_true"].to_numpy(), g["soh_pred"].to_numpy()
        rows.append({
            "cell_id": cell,
            "true_soh_range": yt.max() - yt.min(),
            "pred_soh_range": yp.max() - yp.min(),
            "range_ratio": (yp.max() - yp.min()) / (yt.max() - yt.min()) if (yt.max() - yt.min()) > 0 else np.nan,
            "true_drop": yt[0] - yt[-1], "pred_drop": yp[0] - yp[-1],
            "upward_step_ratio": float(np.mean(np.diff(yp) > 0)),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Task 6: KP detection on optimized predictions
# --------------------------------------------------------------------------- #
def detect_knee(cell, cycles, soh):
    res = zk.detect_knee(cell, cycles, soh)
    return res


def knee_localization(pred, ref_knee):
    pred = pred[pred["cell_id"].isin(cfg.TARGET_CELLS)]
    rows = []
    for (cell, model), g in pred.groupby(["cell_id", "model"]):
        g = g.sort_values("capacity_cycle")
        r = detect_knee(cell, g["capacity_cycle"].to_numpy(), g["soh_pred"].to_numpy())
        ref = ref_knee.get(cell, np.nan)
        kp = r["knee_cycle"] if np.isfinite(r["knee_cycle"]) else np.nan
        rows.append({
            "cell_id": cell, "model": model,
            "knee_detected": np.isfinite(r["knee_cycle"]),
            "reliability": r["knee_reliability"],
            "detection_status": r["knee_status"],
            "predicted_knee_cycle": kp, "predicted_knee_soh": r["knee_soh"],
            "reference_knee_cycle": ref,
            "signed_error": (kp - ref) if np.isfinite(kp) and np.isfinite(ref) else np.nan,
            "absolute_error": abs(kp - ref) if np.isfinite(kp) and np.isfinite(ref) else np.nan,
            "relative_error_pct": abs(kp - ref) / ref * 100 if np.isfinite(kp) and np.isfinite(ref) and ref > 0 else np.nan,
            "failure_reason": r["notes"] if not np.isfinite(r["knee_cycle"]) else "",
        })
    return pd.DataFrame(rows)


def control_false_alarm(pred):
    rows = []
    for model in cfg.MODELS:
        sub = pred[(pred["model"] == model) & (pred["cell_id"].isin(cfg.CONTROL_CELLS))]
        n_cand, n_rel = 0, 0
        for cell in cfg.CONTROL_CELLS:
            g = sub[sub["cell_id"] == cell].sort_values("capacity_cycle")
            r = detect_knee(cell, g["capacity_cycle"].to_numpy(), g["soh_pred"].to_numpy())
            if np.isfinite(r["knee_cycle"]):
                n_cand += 1
                if r["knee_reliability"] in ("HIGH", "MEDIUM"):
                    n_rel += 1
        n = len(cfg.CONTROL_CELLS)
        rows.append({"model": model, "n_control": n, "n_candidate": n_cand, "n_reliable": n_rel,
                     "candidate_ratio": n_cand / n, "reliable_ratio": n_rel / n})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    rng = np.random.default_rng(cfg.RANDOM_STATE)
    si = load_state_I()
    summary = build_state_I_summary(si)
    summary.to_csv(OUT / "state_I_dataset_summary.csv", index=False)

    features = [c for c in si.columns if c.startswith(cfg.FEATURE_PREFIXES)]
    si = si[["cell_id", "spectrum_id", "capacity_cycle", "eis_cycle", "eis_temperature", cfg.LABEL] + features].copy()
    si.to_csv(OUT / "state_I_features.csv", index=False)

    # Task 2: enhanced features
    enh, delta_cols, rel_cols = build_enhanced(si, features)
    schemes = {
        "B1_state_I": features,
        "B2_state_I_delta": features + delta_cols,
        "B3_state_I_relative": features + delta_cols + rel_cols,
    }
    enh.to_csv(OUT / "state_I_enhanced_features.csv", index=False)

    # feature dictionary
    feat_dict = [{"feature": c, "scheme": "raw", "formula": "original EIS feature"} for c in features]
    feat_dict += [{"feature": c, "scheme": "delta", "formula": "F_i(t) - F_i(t0)"} for c in delta_cols]
    feat_dict += [{"feature": c, "scheme": "relative", "formula": "(F_i(t)-F_i(t0))/|F_i(t0)|, |t0|>1e-6"} for c in rel_cols]
    pd.DataFrame(feat_dict).to_csv(OUT / "enhanced_feature_dictionary.csv", index=False)

    # initial reference audit (t0 features per cell)
    ref_rows = []
    for cell in sorted(si["cell_id"].unique()):
        sub = si[si["cell_id"] == cell].sort_values("capacity_cycle")
        ref_rows.append({"cell_id": cell, "t0_cycle": sub["capacity_cycle"].iloc[0],
                         "t0_spectrum": sub["spectrum_id"].iloc[0]})
    pd.DataFrame(ref_rows).to_csv(OUT / "initial_eis_reference_audit.csv", index=False)

    # reference knee
    import glob
    rk_file = glob.glob("results/zhang2020/knee_points*.csv")[0]
    rk = pd.read_csv(rk_file).set_index("cell_id")
    ref_knee = {c: rk.loc[c, "knee_cycle"] for c in cfg.TARGET_CELLS}

    # B0: reuse existing predictions (state I filter)
    base_pred = pd.read_csv(cfg.BASELINE_PREDICTIONS_FILE, low_memory=False)
    bp = base_pred[base_pred["dataset"] == "zhang2020"].copy()
    bp["state"] = bp["spectrum_id"].astype(str).str.extract(r"_state([IVX]+)_")
    bp["eis_cycle"] = bp["spectrum_id"].astype(str).str.extract(r"_c(\d+)$").astype(float)
    bp["capacity_cycle"] = bp["eis_cycle"] - cfg.EIS_TO_CAPACITY_OFFSET
    b0 = bp[bp["state"] == cfg.STATE].copy()
    b0 = b0.rename(columns={"y_true": "soh_true", "y_pred": "soh_pred"})

    # run B1/B2/B3
    all_pred = {}
    for scheme, cols in schemes.items():
        print(f"Training {scheme} ...")
        for model in cfg.MODELS:
            pred, fold = run_loco(enh, cols, model, rng)
            pred["model"] = model
            pred["scheme"] = scheme
            all_pred.setdefault(scheme, []).append(pred)
        all_pred[scheme] = pd.concat(all_pred[scheme], ignore_index=True)
        all_pred[scheme].to_csv(OUT / f"optimized_oof_{scheme}.csv", index=False)

    # metrics
    metric_rows = []
    cell_err_rows = []
    traj_rows = []
    knee_rows = []
    # B0
    b0_all = b0.copy()
    m = overall_metrics(b0_all)
    metric_rows.append({"scheme": "B0_original", "model": "all", **m, "n": len(b0_all)})
    for model in cfg.MODELS:
        sub = b0_all[b0_all["model"] == model]
        m = overall_metrics(sub)
        metric_rows.append({"scheme": "B0_original", "model": model, **m, "n": len(sub)})
        cell_err_rows.append(cell_metrics(sub).assign(model=model, scheme="B0_original"))
        traj_rows.append(trajectory_diagnostics(sub).assign(model=model, scheme="B0_original"))
        sub["model"] = model
        knee_rows.append(knee_localization(sub, ref_knee).assign(scheme="B0_original"))
    for scheme in schemes:
        pred = all_pred[scheme]
        for model in cfg.MODELS:
            sub = pred[pred["model"] == model]
            m = overall_metrics(sub)
            metric_rows.append({"scheme": scheme, "model": model, **m, "n": len(sub)})
            cell_err_rows.append(cell_metrics(sub).assign(model=model, scheme=scheme))
            traj_rows.append(trajectory_diagnostics(sub).assign(model=model, scheme=scheme))
            knee_rows.append(knee_localization(sub, ref_knee).assign(scheme=scheme))

    pd.DataFrame(metric_rows).to_csv(OUT / "optimization_metrics.csv", index=False)
    pd.concat(cell_err_rows, ignore_index=True).to_csv(OUT / "optimization_cell_error_comparison.csv", index=False)
    pd.concat(traj_rows, ignore_index=True).to_csv(OUT / "optimization_trajectory_diagnostics.csv", index=False)

    knee_df = pd.concat(knee_rows, ignore_index=True)
    knee_df.to_csv(OUT / "optimization_knee_detection_results.csv", index=False)
    knee_df.to_csv(OUT / "optimization_knee_localization_results.csv", index=False)

    # false alarm per scheme+model
    fa_rows = []
    for scheme, pred in [("B0_original", b0_all)] + [(s, all_pred[s]) for s in schemes]:
        fa = control_false_alarm(pred)
        fa["scheme"] = scheme
        fa_rows.append(fa)
    fa_df = pd.concat(fa_rows, ignore_index=True)
    fa_df.to_csv(OUT / "optimization_false_alarm_summary.csv", index=False)
    fa_df.to_csv(OUT / "optimization_control_knee_results.csv", index=False)

    # comprehensive summary
    comp_rows = []
    for scheme in ["B0_original"] + list(schemes):
        for model in cfg.MODELS:
            mrow = next(r for r in metric_rows if r["scheme"] == scheme and r["model"] == model)
            k = knee_df[(knee_df["scheme"] == scheme) & (knee_df["model"] == model)]
            n_cand = int(k["knee_detected"].sum())
            n_rel = int((k["knee_detected"] & k["reliability"].isin(["HIGH", "MEDIUM"])).sum())
            mae_k = k[k["knee_detected"]]["absolute_error"].mean() if n_cand else np.nan
            fa = fa_df[(fa_df["scheme"] == scheme) & (fa_df["model"] == model)].iloc[0]
            comp_rows.append({
                "scheme": scheme, "model": model,
                "r2": mrow["r2"], "mae": mrow["mae"], "rmse": mrow["rmse"],
                "n_candidate_kp": n_cand, "n_reliable_kp": n_rel,
                "kp_mae_cycles": mae_k, "false_alarm_ratio": fa["candidate_ratio"],
            })
    comp = pd.DataFrame(comp_rows)
    comp.to_csv(OUT / "optimization_comprehensive_summary.csv", index=False)

    # plot-ready
    mpr = comp[["scheme", "model", "r2", "mae", "rmse"]]
    mpr.to_csv(OUT / "metrics_plot_ready.csv", index=False)
    pd.concat(cell_err_rows, ignore_index=True).to_csv(OUT / "cell_error_plot_ready.csv", index=False)
    knee_df.to_csv(OUT / "knee_errors_plot_ready.csv", index=False)
    fa_df.to_csv(OUT / "false_alarm_plot_ready.csv", index=False)

    # trajectory plot-ready: B0 vs B1 vs B2 vs B3 for target cells
    traj_plot = []
    for scheme, pred in [("B0_original", b0_all)] + [(s, all_pred[s]) for s in schemes]:
        for model in cfg.MODELS:
            sub = pred[(pred["model"] == model) & (pred["cell_id"].isin(cfg.TARGET_CELLS))]
            sub = sub.sort_values(["cell_id", "capacity_cycle"])
            for _, r in sub.iterrows():
                traj_plot.append({"cell_id": r["cell_id"], "model": model, "scheme": scheme,
                                  "capacity_cycle": r["capacity_cycle"],
                                  "soh_true": r["soh_true"], "soh_pred": r["soh_pred"]})
    pd.DataFrame(traj_plot).to_csv(OUT / "trajectory_plot_ready.csv", index=False)
    knee_df.to_csv(OUT / "knee_markers_plot_ready.csv", index=False)

    # report
    print("=== optimization metrics (per model per scheme) ===")
    print(pd.DataFrame(metric_rows).pivot_table(index="model", columns="scheme", values="r2").round(4).to_string())
    print("\n=== MAE ===")
    print(pd.DataFrame(metric_rows).pivot_table(index="model", columns="scheme", values="mae").round(4).to_string())
    print("\n=== KP detection (target cells, per model per scheme) ===")
    print(comp[["scheme", "model", "n_candidate_kp", "n_reliable_kp", "kp_mae_cycles", "false_alarm_ratio"]].round(3).to_string(index=False))
    print(f"\nSaved {len(list(OUT.rglob('*')))} files under {OUT}/")

    # write summaries
    write_summary(comp, metric_rows)


def write_summary(comp, metric_rows):
    lines = ["# Stage 4A Summary\n"]
    lines.append("## Metrics (R2)\n")
    piv = pd.DataFrame(metric_rows).pivot_table(index="model", columns="scheme", values="r2").round(4)
    lines.append(piv.to_markdown())
    lines.append("\n## Metrics (MAE)\n")
    piv2 = pd.DataFrame(metric_rows).pivot_table(index="model", columns="scheme", values="mae").round(4)
    lines.append(piv2.to_markdown())
    lines.append("\n## KP detection (target cells)\n")
    lines.append(comp[["scheme", "model", "n_candidate_kp", "n_reliable_kp", "kp_mae_cycles", "false_alarm_ratio"]].round(3).to_markdown(index=False))
    (OUT / "stage4A_summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
