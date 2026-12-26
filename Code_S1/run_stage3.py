"""Stage 3: new SOH baselines — M0 (mean), M1 (raw-spectrum GPR), M2 (96-feature GPR).

Uses the feature matrices and spectra from the current run. M1 and M2
share the SAME outer folds, sample order and per-fold subsample indices.
"""

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

S3 = __import__('pathlib').Path(__file__).resolve().parent
V2 = __import__('pathlib').Path(__file__).resolve().parent
sys.path.insert(0, str(S3 / "01_source_code"))

DATASETS = ["stanford", "zhang2020", "denso", "niri", "kit"]
LABEL = {"stanford": "SOH_calculated", "zhang2020": "SOH_calculated",
         "denso": "SOH_official", "niri": "SOH_official", "kit": "SOH_calculated"}
GPR_MAX = 1500
SEED = 42
FEATURE_PREFIXES = ("stat_", "nyq_", "band_")


def gpr():
    k = ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=1.0)
    return GaussianProcessRegressor(kernel=k, normalize_y=True, n_restarts_optimizer=0, random_state=SEED)


def load_engineered(ds):
    df = pd.read_csv(V2 / f"processed/{ds}/eis_features.csv", low_memory=False)
    df = df.dropna(subset=[LABEL[ds]]).reset_index(drop=True)
    feats = [c for c in df.columns if c.startswith(FEATURE_PREFIXES)]
    return df, feats


def load_raw(ds):
    """Build raw spectrum features (Z_re + Z_im, freq desc) from long table."""
    long = pd.read_csv(V2 / f"processed/{ds}/eis_clean_long.csv", low_memory=False)
    df, _ = load_engineered(ds)  # for the same valid spectrum set + order
    valid_ids = df["spectrum_id"].tolist()
    long = long[long["spectrum_id"].isin(set(valid_ids))]
    # sort frequencies descending, build vectors
    rows = {}
    for sid, g in long.groupby("spectrum_id"):
        g = g.sort_values("frequency", ascending=False)
        freqs = g["frequency"].to_numpy(float)
        zre = g["Z_re"].to_numpy(float)
        zim = g["Z_im"].to_numpy(float)
        rows[sid] = (freqs, zre, zim)
    # union of frequencies (for variable grids)
    all_freqs = set()
    for sid, (f, _, _) in rows.items():
        all_freqs.update(f)
    all_freqs = sorted(all_freqs, reverse=True)
    n_freq = len(all_freqs)
    cols = [f"Zre_{i}" for i in range(n_freq)] + [f"Zim_{i}" for i in range(n_freq)]
    feat_rows = []
    for sid in valid_ids:
        f, zre, zim = rows[sid]
        fmap = {float(ff): (zre[k], zim[k]) for k, ff in enumerate(f)}
        vec = []
        for ff in all_freqs:
            if ff in fmap:
                vec += [fmap[ff][0], fmap[ff][1]]
            else:
                vec += [np.nan, np.nan]
        feat_rows.append(vec)
    X = pd.DataFrame(feat_rows, columns=[f"F{i}" for i in range(2 * n_freq)])
    return df, X, all_freqs


def load_common_freq(ds):
    """M1a: common measured frequencies only (for variable-grid datasets)."""
    long = pd.read_csv(V2 / f"processed/{ds}/eis_clean_long.csv", low_memory=False)
    df, _ = load_engineered(ds)
    valid_ids = df["spectrum_id"].tolist()
    long = long[long["spectrum_id"].isin(set(valid_ids))]
    # frequency sets per spectrum
    fsets = long.groupby("spectrum_id")["frequency"].apply(lambda s: set(s.round(6)))
    common = set.intersection(*[set(s) for s in fsets]) if len(fsets) else set()
    common = sorted(common, reverse=True)
    rows = {}
    for sid, g in long.groupby("spectrum_id"):
        g = g[g["frequency"].round(6).isin(set(common))].sort_values("frequency", ascending=False)
        rows[sid] = (g["Z_re"].to_numpy(float), g["Z_im"].to_numpy(float))
    X = pd.DataFrame([list(rows[sid][0]) + list(rows[sid][1]) for sid in valid_ids])
    return df, X, common


def _subsample_idx(n, groups, max_points, rng):
    if n <= max_points:
        return np.arange(n)
    cells = np.unique(groups)
    per = max(1, max_points // len(cells))
    idx = []
    for c in cells:
        ci = np.where(groups == c)[0]
        idx.append(ci if len(ci) <= per else rng.choice(ci, size=per, replace=False))
    idx = np.concatenate(idx)
    if len(idx) > max_points:
        idx = rng.choice(idx, size=max_points, replace=False)
    return idx


def run_gpr(df, X, label, rng, max_points=GPR_MAX, name=""):
    y = df[label].to_numpy(float)
    groups = df["cell_id"].to_numpy()
    Xn = X.to_numpy(float)
    pred_rows, sample_rows, kernel_rows = [], [], []
    from joblib import Parallel, delayed
    def single(tr,te,idx):
        pred_rows, sample_rows, kernel_rows = [], [], []
        Xtr_full, ytr_full = Xn[tr], y[tr]
        Xtr, ytr = Xtr_full[idx], ytr_full[idx]
        imp = SimpleImputer(strategy="median").fit(Xtr)
        sc = StandardScaler().fit(imp.transform(Xtr))
        Xtr_p = sc.transform(imp.transform(Xtr))
        Xte_p = sc.transform(imp.transform(Xn[te]))
        m = gpr()
        m.fit(Xtr_p, ytr)
        pred = m.predict(Xte_p)
        cell = groups[te][0]
        for j in range(len(te)):
            resid = float(pred[j] - y[te][j])
            pred_rows.append({"cell_id": cell, "spectrum_id": df["spectrum_id"].iloc[te[j]],
                              "y_true": y[te][j], "y_pred": float(pred[j]),
                              "residual": resid, "absolute_error": abs(resid)})
        sample_rows.append({"test_cell": cell, "n_train_before": int(len(tr)),
                            "n_train_after": int(len(idx)),
                            "sampled_spectrum_ids": ";".join(df["spectrum_id"].iloc[tr].iloc[idx].tolist())})
        kernel_rows.append({"test_cell": cell, "kernel_theta": str(m.kernel_.theta),
                            "log_marginal_likelihood": float(m.log_marginal_likelihood())})
        return pred_rows,sample_rows,kernel_rows
    tasks=[(tr,te,_subsample_idx(len(tr),groups[tr],max_points,rng)) for tr,te in LeaveOneGroupOut().split(Xn,y,groups)]
    for pr,sa,ke in Parallel(n_jobs=4,prefer='threads')(delayed(single)(*task) for task in tasks):
        pred_rows.extend(pr)
        sample_rows.extend(sa)
        kernel_rows.extend(ke)
    return pd.DataFrame(pred_rows), pd.DataFrame(sample_rows), pd.DataFrame(kernel_rows)


def run_mean(df, label):
    y = df[label].to_numpy(float)
    groups = df["cell_id"].to_numpy()
    X = np.zeros((len(y), 1))
    pred_rows, fold_rows = [], []
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        mean = float(np.mean(y[tr]))
        cell_means = df.iloc[tr].groupby("cell_id")[label].mean()
        cell_equal = float(cell_means.mean())
        cell = groups[te][0]
        for j in range(len(te)):
            pred_rows.append({"cell_id": cell, "spectrum_id": df["spectrum_id"].iloc[te[j]],
                              "y_true": y[te][j], "y_pred": mean,
                              "residual": float(mean - y[te][j]), "absolute_error": abs(mean - y[te][j])})
        fold_rows.append({"dataset": df["dataset"].iloc[0], "outer_fold": cell, "test_cell": cell,
                          "n_train_cells": int(len(np.unique(groups[tr]))),
                          "n_train_spectra": int(len(tr)), "n_test_spectra": int(len(te)),
                          "train_mean_soh": mean, "train_cell_equal_mean_soh": cell_equal})
    return pd.DataFrame(pred_rows), pd.DataFrame(fold_rows)


def main():
    mean_preds, mean_folds, mean_metrics = [], [], []
    raw_preds, eng_preds, sample_manifests, kernel_manifests = {}, {}, {}, {}
    audit_rows = []

    for ds in DATASETS:
        print(f"\n=== {ds} ===")
        df, feats = load_engineered(ds)
        X_eng = df[feats]
        df_raw, X_raw, all_freqs = load_raw(ds)
        assert list(df_raw["spectrum_id"]) == list(df["spectrum_id"]), "sample order mismatch"

        # frequency audit
        long = pd.read_csv(V2 / f"processed/{ds}/eis_clean_long.csv", low_memory=False)
        n_grids = long.groupby("spectrum_id")["frequency"].nunique().value_counts().to_dict()
        audit_rows.append({"dataset": ds, "n_freq_grids": len(n_grids),
                           "grid_sizes": str(n_grids), "union_freq_count": len(all_freqs),
                           "raw_dim": X_raw.shape[1], "engineered_dim": X_eng.shape[1]})

        rng = np.random.default_rng(SEED)
        # M0 mean
        mp, mf = run_mean(df, LABEL[ds])
        mean_preds.append(mp.assign(dataset=ds))
        mean_folds.append(mf)

        # M2 engineered GPR (fair, same subsample as M1)
        t0 = time.time()
        ep, esamp, _ = run_gpr(df, X_eng, LABEL[ds], rng, name="M2")
        t_eng = time.time() - t0

        # M1 raw GPR (regenerate the SAME subsample: reset rng)
        rng2 = np.random.default_rng(SEED)
        t0 = time.time()
        rp, rsamp, rk = run_gpr(df_raw, X_raw, LABEL[ds], rng2, name="M1")
        t_raw = time.time() - t0

        raw_preds[ds] = rp
        eng_preds[ds] = ep
        sample_manifests[ds] = esamp  # engineered; raw uses same indices (verify)
        kernel_manifests[ds] = rk

        # verify subsample identity: same sampled ids for M1 and M2
        m1_ids = rsamp["sampled_spectrum_ids"].tolist()
        m2_ids = esamp["sampled_spectrum_ids"].tolist()
        same = m1_ids == m2_ids
        print(f"  M1/M2 subsample identity match: {same} | raw_dim={X_raw.shape[1]} eng_dim={X_eng.shape[1]} | t_raw={t_raw:.0f}s t_eng={t_eng:.0f}s")

        # save per-dataset
        rp.to_csv(S3 / "06_raw_gpr" / f"gpr_raw_{ds}.csv", index=False)
        ep.to_csv(S3 / "07_engineered_gpr" / f"gpr_engineered_{ds}.csv", index=False)
        esamp.to_csv(S3 / "04_training_splits" / f"gpr_subsample_{ds}.csv", index=False)
        rk.to_csv(S3 / "06_raw_gpr" / f"gpr_kernel_{ds}.csv", index=False)

    # combine
    pd.DataFrame(audit_rows).to_csv(S3 / "02_data_audit/frequency_grid_audit.csv", index=False)
    pd.concat(mean_preds).to_csv(S3 / "05_mean_baseline/mean_baseline_predictions.csv", index=False)
    pd.concat(mean_folds).to_csv(S3 / "05_mean_baseline/mean_baseline_fold_results.csv", index=False)
    pd.concat(raw_preds.values()).to_csv(S3 / "06_raw_gpr/gpr_raw_predictions.csv", index=False)
    pd.concat(eng_preds.values()).to_csv(S3 / "07_engineered_gpr/gpr_engineered_predictions.csv", index=False)
    pd.concat(sample_manifests.values()).to_csv(S3 / "04_training_splits/gpr_training_sample_manifest.csv", index=False)
    print("\ndone")


if __name__ == "__main__":
    main()
