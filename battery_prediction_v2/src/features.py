"""
features.py — Feature builders and data loading
================================================

Provides:
  - ECMFeatureBuilder   : ECM parameter features with physical validity checks
  - EISFeatureBuilder   : Raw EIS → PCA features
  - _build_fold_features: Per-fold feature assembly (no leakage)
  - _probe_features     : Full-train feature probe (for GPR n_features + importance)
  - _extract_importance : Tree-model feature importance extractor
  - load_data           : Strict train/test split, returns structured dict
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import os

# ============================================================================
# 路径配置
# ============================================================================

DATA_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
PROJECT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
TRAIN_CSV   = os.path.join(DATA_DIR, "train.csv")
TEST_CSV    = os.path.join(DATA_DIR, "test.csv")
ECM_PARAMS_CSV_HQ   = os.path.join(PROJECT_DIR, "outputs", "ecm_parameters_high_quality.csv")
ECM_PARAMS_CSV_ORIG = os.path.join(DATA_DIR, "DensoData_EIS_parameters.csv")
ECM_PARAMS_CSV = ECM_PARAMS_CSV_HQ if os.path.exists(ECM_PARAMS_CSV_HQ) else ECM_PARAMS_CSV_ORIG

OUTPUT_DIR   = os.path.join(PROJECT_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42


# ============================================================================
# Part 1: Decoupled feature builders
# ============================================================================

class ECMFeatureBuilder:
    """
    ECM parameter feature builder — decoupled from EIS.

    Adds physical validity checks beyond isfinite:
      R0 > 1e-6, R1 > 1e-12, R2 > 1e-12
    Samples failing these thresholds are marked invalid regardless of NaN status.
    This catches degenerate fits (e.g. R1≈0) that isfinite misses.

    fit() must only be called on training data.
    """

    ECM_COLS = ['L0', 'R0', 'R1', 'C1', 'R2', 'C2', 'Wo2_0', 'Wo2_1', 'C3']

    def __init__(self, include_derived=True, include_residual_pct=False,
                 n_select=12, verbose=False):
        self.include_derived      = include_derived
        self.include_residual_pct = include_residual_pct
        self.n_select             = n_select
        self.verbose              = verbose
        self.selected_indices     = None
        self.feature_names_out    = None
        self.scaler               = StandardScaler()

    def fit(self, ecm_df, y):
        X_raw, names = self._build_raw(ecm_df)
        phys_ok   = self._physical_validity(ecm_df)
        finite_ok = np.all(np.isfinite(X_raw), axis=1)
        y_ok      = np.isfinite(y)
        valid     = phys_ok & finite_ok & y_ok

        correlations = []
        for i, name in enumerate(names):
            col = X_raw[:, i]
            if valid.sum() > 10 and np.std(col[valid]) > 1e-10:
                r = np.corrcoef(col[valid], y[valid])[0, 1]
                correlations.append((i, abs(r) if np.isfinite(r) else 0.0, name))
            else:
                correlations.append((i, 0.0, name))

        correlations.sort(key=lambda x: x[1], reverse=True)
        top = correlations[:self.n_select]
        self.selected_indices  = [c[0] for c in top]
        self.feature_names_out = [c[2] for c in top]

        if self.verbose:
            print(f"  ECM特征相关性 (Top {self.n_select}):")
            for _, r, n in top:
                print(f"    {n:20s}: |r| = {r:.4f}")

        X_sel = X_raw[:, self.selected_indices]
        fit_mask = np.all(np.isfinite(X_sel), axis=1)
        self.scaler.fit(X_sel[fit_mask])
        return self

    def transform(self, ecm_df):
        """Returns (X_scaled, valid_mask)."""
        X_raw, _ = self._build_raw(ecm_df)
        phys_ok  = self._physical_validity(ecm_df)
        X_sel    = X_raw[:, self.selected_indices]
        fin_ok   = np.all(np.isfinite(X_sel), axis=1)
        valid    = phys_ok & fin_ok

        X_out = np.zeros((len(ecm_df), len(self.selected_indices)))
        if valid.any():
            X_out[valid] = self.scaler.transform(X_sel[valid])
        return X_out, valid

    def fit_transform(self, ecm_df, y):
        self.fit(ecm_df, y)
        return self.transform(ecm_df)

    # ------------------------------------------------------------------
    def _physical_validity(self, ecm_df):
        """
        Physical plausibility check.
        Flags samples where key resistances are below physically meaningful
        thresholds — these indicate failed ECM fits even when values are finite.
        """
        valid = np.ones(len(ecm_df), dtype=bool)
        thresholds = {'R0': 1e-6, 'R1': 1e-12, 'R2': 1e-12}
        for col, thr in thresholds.items():
            if col in ecm_df.columns:
                v = ecm_df[col].values
                valid &= np.isfinite(v) & (v > thr)
        return valid

    def _build_raw(self, ecm_df):
        cols = [c for c in self.ECM_COLS if c in ecm_df.columns]
        X    = ecm_df[cols].values.astype(float).copy()
        names = cols.copy()

        if self.include_derived and all(c in ecm_df.columns
                                        for c in ['R0', 'R1', 'R2', 'C1', 'C2', 'C3',
                                                   'Wo2_0', 'Wo2_1']):
            R0  = ecm_df['R0'].values
            R1  = ecm_df['R1'].values
            R2  = ecm_df['R2'].values
            C1  = ecm_df['C1'].values
            C2  = ecm_df['C2'].values
            C3  = ecm_df['C3'].values
            Wo0 = ecm_df['Wo2_0'].values
            Wo1 = ecm_df['Wo2_1'].values
            eps = 1e-10

            tau_sei = R1 * C1
            tau_ct  = R2 * C2

            derived = np.column_stack([
                R0 + R1 + R2,                         # R_total
                R1 / (R0 + eps),                      # R_sei_ratio
                R2 / (R0 + eps),                      # R_ct_ratio
                R1 / (R2 + eps),                      # R1_R2_ratio
                tau_sei,                              # tau_sei
                tau_ct,                               # tau_ct
                tau_sei / (tau_ct + eps),             # tau_ratio
                Wo0 / (R0 + eps),                     # Wo_R0_ratio
                Wo0 * Wo1,                            # Wo_product
                C1 / (C2 + eps),                      # C_ratio
                np.log1p(np.clip(C3,  0, None)),      # C3_log
                np.log1p(np.clip(C1,  0, None)),      # C1_log
                (R0 + R1 + R2) * (Wo0 + eps),         # aging_index
                np.log1p(np.clip(R1,  0, None)),      # log_R1
                np.log1p(np.clip(R2,  0, None)),      # log_R2
            ])
            derived_names = [
                'R_total', 'R_sei_ratio', 'R_ct_ratio', 'R1_R2_ratio',
                'tau_sei', 'tau_ct', 'tau_ratio',
                'Wo_R0_ratio', 'Wo_product',
                'C_ratio', 'C3_log', 'C1_log',
                'aging_index', 'log_R1', 'log_R2',
            ]
            X     = np.hstack([X, derived])
            names = names + derived_names

        if self.include_residual_pct and 'residual_percent' in ecm_df.columns:
            rp    = ecm_df['residual_percent'].values.reshape(-1, 1).astype(float)
            X     = np.hstack([X, rp])
            names = names + ['residual_percent']

        return X, names


class EISFeatureBuilder:
    """
    Raw EIS (276 columns) → standardised PCA features.
    fit() must only be called on training data.
    """

    def __init__(self, n_components=10, verbose=False):
        self.n_components = n_components
        self.verbose      = verbose
        self.scaler       = StandardScaler()
        self.pca          = None   # created at fit time with safe n_components

    def fit(self, eis_X):
        n_comp = min(self.n_components, eis_X.shape[0] - 1, eis_X.shape[1])
        self.pca = PCA(n_components=n_comp, random_state=RANDOM_STATE)
        scaled = self.scaler.fit_transform(eis_X)
        self.pca.fit(scaled)
        if self.verbose:
            ev = self.pca.explained_variance_ratio_.sum()
            print(f"  EIS PCA {n_comp}PC: 累计解释方差 {ev:.3f}")
        return self

    def transform(self, eis_X):
        scaled = self.scaler.transform(eis_X)
        return self.pca.transform(scaled)

    def fit_transform(self, eis_X):
        self.fit(eis_X)
        return self.transform(eis_X)


# ============================================================================
# Part 2: Fold-level feature assembly
# ============================================================================

def _build_fold_features(ecm_tr, y_tr, eis_tr, ecm_val, eis_val,
                          ecm_kw, eis_kw, use_ecm, use_eis):
    """
    Build features for one CV fold.
    All builders are fit on the train subset only, then applied to val.

    Returns: X_tr, valid_tr, X_val, valid_val
    """
    parts_tr, parts_val = [], []
    valid_tr = valid_val = None

    if use_ecm and ecm_tr is not None:
        b = ECMFeatureBuilder(**ecm_kw)
        X_ecm_tr,  vm_tr  = b.fit_transform(ecm_tr, y_tr)
        X_ecm_val, vm_val = b.transform(ecm_val)
        parts_tr.append(X_ecm_tr)
        parts_val.append(X_ecm_val)
        valid_tr  = vm_tr
        valid_val = vm_val

    if use_eis and eis_tr is not None:
        b = EISFeatureBuilder(**eis_kw)
        X_eis_tr  = b.fit_transform(eis_tr)
        X_eis_val = b.transform(eis_val)
        parts_tr.append(X_eis_tr)
        parts_val.append(X_eis_val)
        if valid_tr is None:
            valid_tr  = np.ones(len(eis_tr),  dtype=bool)
            valid_val = np.ones(len(eis_val), dtype=bool)

    X_tr  = np.hstack(parts_tr)
    X_val = np.hstack(parts_val)
    return X_tr, valid_tr, X_val, valid_val


def _probe_features(ecm_df, y, eis_X, ecm_kw, eis_kw, use_ecm, use_eis):
    """
    Fit builders once on full train data.
    Returns (n_features, feature_names, X_full, valid_mask).

    X_full / valid_mask are used after CV to fit the best model for
    feature-importance extraction without a second data scan.
    """
    parts, names, valid = [], [], None

    if use_ecm and ecm_df is not None:
        b = ECMFeatureBuilder(**ecm_kw)
        X_ecm, vm = b.fit_transform(ecm_df, y)
        parts.append(X_ecm)
        names.extend(b.feature_names_out)
        valid = vm

    if use_eis and eis_X is not None:
        b_eis = EISFeatureBuilder(**eis_kw)
        X_eis = b_eis.fit_transform(eis_X)
        parts.append(X_eis)
        n_comp = b_eis.pca.n_components_
        names.extend([f'EIS_PC{i+1}' for i in range(n_comp)])
        if valid is None:
            valid = np.ones(len(eis_X), dtype=bool)

    if not parts:
        return 1, ['feature_0'], np.zeros((1, 1)), np.array([True])

    X = np.hstack(parts)
    if valid is None:
        valid = np.ones(len(X), dtype=bool)
    return X.shape[1], names, X, valid


def _extract_importance(model, feature_names):
    """
    Return {feature: importance} for tree-based models; None for GPR/SVR.
    Unwraps sklearn Pipeline before checking.
    """
    m = model
    if hasattr(m, 'named_steps'):          # Pipeline
        m = list(m.named_steps.values())[-1]
    if hasattr(m, 'feature_importances_'):
        imp = m.feature_importances_
        if len(imp) == len(feature_names):
            return dict(zip(feature_names, imp.tolist()))
    return None


# ============================================================================
# Part 3: Data loading
# ============================================================================

def load_data():
    """
    Load and split data into structured dict.

    Returns dict with keys:
      eis_train / eis_test  — full train.csv / test.csv data (all samples)
      ecm_train / ecm_test  — ECM-aligned subsets
      has_quality           — whether ECM file has a 'quality' column
      has_residual          — whether ECM file has 'residual_percent' column
    """
    print("加载数据...")

    train_df = pd.read_csv(TRAIN_CSV)
    test_df  = pd.read_csv(TEST_CSV)
    n_train  = len(train_df)
    n_test   = len(test_df)

    eis_all = pd.concat([train_df, test_df], ignore_index=True)
    y_all   = eis_all.iloc[:, 0].values
    eis_X   = eis_all.iloc[:, 1:].values

    print(f"  train.csv: {n_train} 样本  |  test.csv: {n_test} 样本  "
          f"|  EIS特征: {eis_X.shape[1]} 维")

    # Full EIS splits (no ECM required — all samples available)
    eis_train = {'y': y_all[:n_train], 'X': eis_X[:n_train]}
    eis_test  = {'y': y_all[n_train:], 'X': eis_X[n_train:]}

    # ECM-aligned splits
    print(f"  ECM文件: {os.path.basename(ECM_PARAMS_CSV)}")
    ecm_raw = pd.read_csv(ECM_PARAMS_CSV)
    has_quality  = 'quality'          in ecm_raw.columns
    has_residual = 'residual_percent' in ecm_raw.columns

    if 'capacity' in ecm_raw.columns:
        # High-quality file with sample_idx — precise alignment
        tr_mask = ecm_raw['sample_idx'] < n_train
        te_mask = ecm_raw['sample_idx'] >= n_train

        ecm_tr_df = ecm_raw[tr_mask].reset_index(drop=True)
        ecm_te_df = ecm_raw[te_mask].reset_index(drop=True)

        y_ecm_tr  = ecm_tr_df['capacity'].values
        y_ecm_te  = ecm_te_df['capacity'].values
        eis_ecm_tr = eis_X[ecm_tr_df['sample_idx'].values.astype(int)]
        eis_ecm_te = eis_X[ecm_te_df['sample_idx'].values.astype(int)]

    else:
        # Original file — row-order alignment
        n_ecm = len(ecm_raw)
        n_tr  = min(n_ecm, n_train)

        ecm_tr_df  = ecm_raw.iloc[:n_tr].reset_index(drop=True)
        y_ecm_tr   = y_all[:n_tr]
        eis_ecm_tr = eis_X[:n_tr]

        if n_ecm > n_tr:
            ecm_te_df  = ecm_raw.iloc[n_tr:].reset_index(drop=True)
            y_ecm_te   = y_all[n_tr:n_ecm]
            eis_ecm_te = eis_X[n_tr:n_ecm]
        else:
            ecm_te_df = None; y_ecm_te = None; eis_ecm_te = None

    ecm_train = {'ecm_df': ecm_tr_df, 'y': y_ecm_tr,  'eis': eis_ecm_tr}
    ecm_test  = {'ecm_df': ecm_te_df, 'y': y_ecm_te,  'eis': eis_ecm_te}

    n_ecm_tr = len(ecm_tr_df)
    print(f"  ECM训练集: {n_ecm_tr} 样本  |  EIS训练集: {n_train} 样本")
    print(f"  has_quality={has_quality}  has_residual={has_residual}")

    return {
        'eis_train': eis_train, 'eis_test':  eis_test,
        'ecm_train': ecm_train, 'ecm_test':  ecm_test,
        'has_quality': has_quality, 'has_residual': has_residual,
    }
