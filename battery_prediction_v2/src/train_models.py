"""
train_models.py — Model definitions, experiment runner, evaluation, plots
=========================================================================

Provides:
  - EXPERIMENTS          : Six experiment mode definitions
  - build_models         : Returns dict of 7 candidate models
  - run_experiment       : CV for one experiment (no leakage)
  - evaluate_on_test     : Final holdout evaluation
  - plot_experiment_comparison / plot_best_experiment
  - save_feature_importance
  - train_and_evaluate   : High-level entry point (data=None → loads automatically)
"""

import numpy as np
import pandas as pd
import sklearn.base as skbase
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel, Matern
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
import os

from features import (
    _build_fold_features, _probe_features, _extract_importance,
    load_data, OUTPUT_DIR, RANDOM_STATE,
)

warnings.filterwarnings('ignore')

# ============================================================================
# 六种实验配置
# ============================================================================

EXPERIMENTS = [
    {'name': 'ECM_only',          'use_ecm': True,  'use_eis': False, 'quality': 'all',  'residual_pct': False},
    {'name': 'EIS_only',          'use_ecm': False, 'use_eis': True,  'quality': 'all',  'residual_pct': False},
    {'name': 'ECM+EIS',           'use_ecm': True,  'use_eis': True,  'quality': 'all',  'residual_pct': False},
    {'name': 'ECM_HQ_only',       'use_ecm': True,  'use_eis': False, 'quality': 'good', 'residual_pct': False},
    {'name': 'ECM_HQ+LQ',         'use_ecm': True,  'use_eis': False, 'quality': 'all',  'residual_pct': False},
    {'name': 'ECM+residual_pct',  'use_ecm': True,  'use_eis': False, 'quality': 'all',  'residual_pct': True},
]


# ============================================================================
# Part 1: Models
# ============================================================================

def build_models(n_features):
    """
    Seven candidate models.
    XGBoost and LightGBM are added; all others unchanged.

    Hyperparameter rationale for this dataset (~400 samples, 10-22 features):
      - n_estimators=500, lr=0.05  : conservative boosting schedule
      - max_depth=4, num_leaves=15 : limit complexity on small data
      - subsample/colsample=0.8    : stochastic regularisation
      - reg_alpha=0.1, lambda=1.0  : L1+L2 to reduce overfitting
      - importance_type='gain'     : gain-based importance is more
                                     informative than split-count for
                                     features with different value ranges
    """
    gpr_matern = GaussianProcessRegressor(
        kernel=(
            ConstantKernel(1.0, (1e-3, 1e3)) *
            Matern(length_scale=np.ones(n_features), nu=2.5,
                   length_scale_bounds=(1e-3, 1e3)) +
            WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-5, 1.0))
        ),
        n_restarts_optimizer=5, normalize_y=True, random_state=RANDOM_STATE
    )
    gpr_rbf = GaussianProcessRegressor(
        kernel=(
            ConstantKernel(1.0, (1e-3, 1e3)) *
            RBF(length_scale=np.ones(n_features), length_scale_bounds=(1e-3, 1e3)) +
            WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-5, 1.0))
        ),
        n_restarts_optimizer=5, normalize_y=True, random_state=RANDOM_STATE
    )
    rf = RandomForestRegressor(
        n_estimators=300, max_depth=None, min_samples_split=4,
        min_samples_leaf=2, max_features='sqrt',
        random_state=RANDOM_STATE, n_jobs=-1
    )
    gb = GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=4,
        subsample=0.8, min_samples_leaf=3, random_state=RANDOM_STATE
    )
    svr = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR(kernel='rbf', C=10.0, gamma='scale', epsilon=0.01))
    ])
    xgb = XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        min_child_weight=3,
        importance_type='gain',
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=0,
    )
    lgb = LGBMRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=4,
        num_leaves=15,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        min_child_samples=5,
        importance_type='gain',
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    return {
        'XGBoost':        xgb,
        'LightGBM':       lgb,
        'GPR_Matern':     gpr_matern,
        'GPR_RBF':        gpr_rbf,
        'RandomForest':   rf,
        'GradientBoosting': gb,
        'SVR':            svr,
    }


# ============================================================================
# Part 2: Experiment runner
# ============================================================================

def run_experiment(exp_config, data, n_splits=5):
    """
    Run one experiment: select data, apply quality filter, run CV.
    Preprocessing inside every fold — no leakage.

    Returns a result dict with CV metrics for the best model.
    """
    name          = exp_config['name']
    use_ecm       = exp_config['use_ecm']
    use_eis       = exp_config['use_eis']
    quality       = exp_config.get('quality', 'all')
    inc_res_pct   = exp_config.get('residual_pct', False)

    print(f"\n{'─'*60}")
    print(f"实验: {name}")

    # ---- select data source ----
    if use_ecm:
        ecm_df  = data['ecm_train']['ecm_df'].copy()
        y       = data['ecm_train']['y'].copy()
        eis_X   = data['ecm_train']['eis'].copy() if data['ecm_train']['eis'] is not None else None

        # Quality filter
        if quality == 'good' and data['has_quality']:
            mask   = (ecm_df['quality'] == 'good').values
            ecm_df = ecm_df[mask].reset_index(drop=True)
            y      = y[mask]
            eis_X  = eis_X[mask] if eis_X is not None else None
            print(f"  质量筛选: 仅 good  → {len(y)} 样本")
        elif quality == 'all' and data['has_quality']:
            # good + low (failed rows already have NaN params, removed by valid_mask)
            print(f"  质量筛选: good + low → {len(y)} 样本")
        else:
            print(f"  样本数: {len(y)}")

        # residual_percent feature
        if inc_res_pct and not data['has_residual']:
            print("  [跳过 residual_percent: ECM文件无此列]")
            inc_res_pct = False

    else:
        # EIS-only: use all train.csv samples (no ECM required)
        ecm_df = None
        y      = data['eis_train']['y']
        eis_X  = data['eis_train']['X']
        print(f"  样本数: {len(y)} (全量 train.csv)")

    if not use_eis:
        eis_X = None  # don't pass EIS to fold builder when not needed

    ecm_kw = dict(include_derived=True, include_residual_pct=inc_res_pct,
                  n_select=12, verbose=False)
    eis_kw = dict(n_components=10, verbose=False)

    # ---- probe: feature count + names + full-train matrix ----
    n_features, feature_names, X_probe, valid_probe = _probe_features(
        ecm_df, y, eis_X, ecm_kw, eis_kw, use_ecm, use_eis
    )
    print(f"  特征维度: {n_features}  特征: {feature_names}")

    models = build_models(n_features)

    # ---- cross-validation ----
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    split_ref = ecm_df if ecm_df is not None else pd.DataFrame(index=range(len(y)))

    all_model_results = []
    for model_name, model in models.items():
        mae_scores, rmse_scores, r2_scores = [], [], []
        y_true_all, y_pred_all = [], []

        for _, (tr_idx, val_idx) in enumerate(kf.split(split_ref)):
            y_tr, y_val = y[tr_idx], y[val_idx]

            ecm_tr  = ecm_df.iloc[tr_idx].reset_index(drop=True)  if ecm_df is not None else None
            ecm_val = ecm_df.iloc[val_idx].reset_index(drop=True) if ecm_df is not None else None
            eis_tr  = eis_X[tr_idx]  if eis_X is not None else None
            eis_val = eis_X[val_idx] if eis_X is not None else None

            X_tr, valid_tr, X_val, valid_val = _build_fold_features(
                ecm_tr, y_tr, eis_tr, ecm_val, eis_val,
                ecm_kw, eis_kw, use_ecm, use_eis
            )

            X_tr_v,  y_tr_v  = X_tr[valid_tr],   y_tr[valid_tr]
            X_val_v, y_val_v = X_val[valid_val], y_val[valid_val]

            if len(y_tr_v) < 5 or len(y_val_v) == 0:
                continue

            m = skbase.clone(model)
            m.fit(X_tr_v, y_tr_v)
            y_pred = m.predict(X_val_v)

            mae_scores.append(mean_absolute_error(y_val_v, y_pred))
            rmse_scores.append(np.sqrt(mean_squared_error(y_val_v, y_pred)))
            r2_scores.append(r2_score(y_val_v, y_pred))
            y_true_all.extend(y_val_v)
            y_pred_all.extend(y_pred)

        if not mae_scores:
            continue

        all_model_results.append({
            'model_name': model_name,
            'MAE_mean':  np.mean(mae_scores),  'MAE_std':  np.std(mae_scores),
            'RMSE_mean': np.mean(rmse_scores), 'RMSE_std': np.std(rmse_scores),
            'R2_mean':   np.mean(r2_scores),   'R2_std':   np.std(r2_scores),
            'y_true': np.array(y_true_all),
            'y_pred': np.array(y_pred_all),
        })

    if not all_model_results:
        print("  [实验失败: 无足够样本]")
        return None

    best = max(all_model_results, key=lambda r: r['R2_mean'])
    print(f"  ★ {best['model_name']:20s}  "
          f"MAE={best['MAE_mean']:.4f}  RMSE={best['RMSE_mean']:.4f}  R²={best['R2_mean']:.4f}")

    # ---- feature importance: fit best model on full train (probe data) ----
    X_probe_v = X_probe[valid_probe]
    y_probe_v = y[valid_probe]
    m_final = skbase.clone(models[best['model_name']])
    m_final.fit(X_probe_v, y_probe_v)
    importance = _extract_importance(m_final, feature_names)
    if importance:
        top3 = sorted(importance.items(), key=lambda x: -x[1])[:3]
        print(f"    Top-3 特征: " + "  ".join(f"{n}({v:.3f})" for n, v in top3))

    return {
        'exp_name':          name,
        'n_samples':         len(y),
        'n_features':        n_features,
        'feature_names':     feature_names,
        'best_model':        best['model_name'],
        'MAE':               best['MAE_mean'],
        'MAE_std':           best['MAE_std'],
        'RMSE':              best['RMSE_mean'],
        'RMSE_std':          best['RMSE_std'],
        'R2':                best['R2_mean'],
        'R2_std':            best['R2_std'],
        'importance':        importance,
        'all_model_results': all_model_results,
        'best_result':       best,
        # keep for final test evaluation
        '_ecm_df': ecm_df, '_y': y, '_eis_X': eis_X,
        '_ecm_kw': ecm_kw, '_eis_kw': eis_kw,
        '_use_ecm': use_ecm, '_use_eis': use_eis,
    }


def evaluate_on_test(exp_result, data):
    """
    Final holdout evaluation for the best experiment.
    Fit preprocessors + model on full train, predict test.
    """
    use_ecm = exp_result['_use_ecm']
    use_eis = exp_result['_use_eis']
    ecm_kw  = exp_result['_ecm_kw']
    eis_kw  = exp_result['_eis_kw']
    ecm_tr  = exp_result['_ecm_df']
    y_tr    = exp_result['_y']
    eis_tr  = exp_result['_eis_X']

    # select test data
    if use_ecm and data['ecm_test']['ecm_df'] is not None:
        ecm_te  = data['ecm_test']['ecm_df']
        y_te    = data['ecm_test']['y']
        eis_te  = data['ecm_test']['eis']
    elif not use_ecm:
        ecm_te  = None
        y_te    = data['eis_test']['y']
        eis_te  = data['eis_test']['X']
    else:
        return None

    if y_te is None or len(y_te) == 0:
        return None

    X_tr, valid_tr, X_te, valid_te = _build_fold_features(
        ecm_tr, y_tr, eis_tr if use_eis else None,
        ecm_te, eis_te if use_eis else None,
        ecm_kw, eis_kw, use_ecm, use_eis
    )

    X_tr_v, y_tr_v = X_tr[valid_tr], y_tr[valid_tr]
    X_te_v, y_te_v = X_te[valid_te], y_te[valid_te]

    best_model_name = exp_result['best_model']
    model_proto = build_models(exp_result['n_features'])[best_model_name]
    m = skbase.clone(model_proto)
    m.fit(X_tr_v, y_tr_v)
    y_pred = m.predict(X_te_v)

    return {
        'model_name': best_model_name,
        'MAE':    mean_absolute_error(y_te_v, y_pred),
        'RMSE':   np.sqrt(mean_squared_error(y_te_v, y_pred)),
        'R2':     r2_score(y_te_v, y_pred),
        'n_test': len(y_te_v),
        'y_true': y_te_v,
        'y_pred': y_pred,
    }


# ============================================================================
# Part 3: Visualisation
# ============================================================================

def plot_experiment_comparison(results, save_dir=None):
    """Bar chart comparing all experiment modes."""
    valid = [r for r in results if r is not None]
    if not valid:
        return

    names  = [r['exp_name'] for r in valid]
    r2s    = [r['R2']       for r in valid]
    maes   = [r['MAE']      for r in valid]
    r2_std = [r['R2_std']   for r in valid]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # R²
    ax = axes[0]
    colors = ['#2ecc71' if v == max(r2s) else '#3498db' for v in r2s]
    bars = ax.bar(names, r2s, color=colors, edgecolor='black',
                  alpha=0.85, yerr=r2_std, capsize=4)
    ax.set_ylabel('R² (5-Fold CV)', fontsize=12)
    ax.set_title('实验模式对比 — R²', fontsize=13)
    lo = max(0, min(r2s) - 0.1)
    ax.set_ylim([lo, 1.0])
    ax.tick_params(axis='x', rotation=35)
    ax.grid(axis='y', alpha=0.3)
    for bar, v in zip(bars, r2s):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f'{v:.3f}', ha='center', va='bottom', fontsize=8)

    # MAE
    ax = axes[1]
    colors_m = ['#e74c3c' if v == min(maes) else '#e67e22' for v in maes]
    ax.bar(names, maes, color=colors_m, edgecolor='black', alpha=0.85)
    ax.set_ylabel('MAE (5-Fold CV)', fontsize=12)
    ax.set_title('实验模式对比 — MAE', fontsize=13)
    ax.tick_params(axis='x', rotation=35)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    if save_dir:
        p = os.path.join(save_dir, 'experiment_comparison.png')
        plt.savefig(p, dpi=150, bbox_inches='tight')
        print(f"实验对比图已保存: {p}")
    plt.close()


def plot_best_experiment(exp_result, save_dir=None):
    """Model-level breakdown for the best experiment."""
    model_results = exp_result['all_model_results']
    names  = [r['model_name'] for r in model_results]
    r2s    = [r['R2_mean']    for r in model_results]
    maes   = [r['MAE_mean']   for r in model_results]
    r2_std = [r['R2_std']     for r in model_results]
    best   = exp_result['best_result']

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"最优实验: {exp_result['exp_name']}", fontsize=13)

    ax = axes[0]
    colors = ['#2ecc71' if v == max(r2s) else '#3498db' for v in r2s]
    bars = ax.bar(names, r2s, color=colors, edgecolor='black',
                  alpha=0.85, yerr=r2_std, capsize=4)
    ax.set_ylabel('R²'); ax.set_title('模型 R² 对比')
    ax.set_ylim([max(0, min(r2s) - 0.1), 1.0])
    ax.tick_params(axis='x', rotation=30); ax.grid(axis='y', alpha=0.3)
    for bar, v in zip(bars, r2s):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f'{v:.3f}', ha='center', va='bottom', fontsize=8)

    ax = axes[1]
    colors_m = ['#e74c3c' if v == min(maes) else '#e67e22' for v in maes]
    ax.bar(names, maes, color=colors_m, edgecolor='black', alpha=0.85)
    ax.set_ylabel('MAE'); ax.set_title('模型 MAE 对比')
    ax.tick_params(axis='x', rotation=30); ax.grid(axis='y', alpha=0.3)

    ax = axes[2]
    yt, yp = best['y_true'], best['y_pred']
    ax.scatter(yt, yp, alpha=0.5, edgecolors='k', linewidth=0.3, s=20)
    lims = [min(yt.min(), yp.min()) - 0.01, max(yt.max(), yp.max()) + 0.01]
    ax.plot(lims, lims, 'r--', linewidth=2, label='理想')
    ax.set_xlabel('真实容量'); ax.set_ylabel('预测容量')
    ax.set_title(f"{best['model_name']}\nR²={best['R2_mean']:.4f}  MAE={best['MAE_mean']:.4f}")
    ax.legend(); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_dir:
        p = os.path.join(save_dir, 'model_comparison.png')
        plt.savefig(p, dpi=150, bbox_inches='tight')
        print(f"模型对比图已保存: {p}")
    plt.close()

    # residual distribution
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    residuals = yp - yt
    ax2.hist(residuals, bins=35, edgecolor='black', alpha=0.7, color='#3498db')
    ax2.axvline(0, color='r', linestyle='--', linewidth=2)
    ax2.set_xlabel('预测残差'); ax2.set_ylabel('频数')
    ax2.set_title(f"残差分布 ({best['model_name']})")
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_dir:
        p2 = os.path.join(save_dir, 'residual_distribution.png')
        plt.savefig(p2, dpi=150, bbox_inches='tight')
        print(f"残差图已保存: {p2}")
    plt.close()


# ============================================================================
# Part 4: Feature importance output
# ============================================================================

def save_feature_importance(results, save_dir):
    """
    Save a unified feature-importance CSV for all experiments.
    Only tree-based models (XGBoost, LightGBM, RF, GB) produce importance;
    GPR and SVR rows are omitted.
    """
    rows = []
    for r in results:
        if r is None or not r.get('importance'):
            continue
        imp = r['importance']
        for rank, (feat, val) in enumerate(
                sorted(imp.items(), key=lambda x: -x[1]), start=1):
            rows.append({
                'experiment':  r['exp_name'],
                'best_model':  r['best_model'],
                'rank':        rank,
                'feature':     feat,
                'importance':  round(val, 6),
            })
    if not rows:
        print("  (无树模型特征重要性可保存)")
        return
    path = os.path.join(save_dir, 'feature_importance.csv')
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"特征重要性已保存: {path}")


# ============================================================================
# Part 5: High-level entry point
# ============================================================================

def train_and_evaluate(data=None):
    """
    Run all 6 experiment modes, print summary, save outputs.

    Parameters
    ----------
    data : dict or None
        Output of load_data(). If None, data is loaded automatically.

    Returns
    -------
    list of result dicts (one per experiment)
    """
    print("=" * 65)
    print("Battery Capacity Prediction — 六种实验模式对比")
    print("=" * 65)

    if data is None:
        data = load_data()

    # ---- run all experiments ----
    results = []
    for exp in EXPERIMENTS:
        r = run_experiment(exp, data)
        results.append(r)

    valid_results = [r for r in results if r is not None]

    # ---- summary table ----
    print("\n" + "=" * 65)
    print("实验汇总（5-Fold CV on train set）")
    print("=" * 65)
    hdr = f"  {'实验名称':<22} {'样本':>5} {'特征':>5} {'最优模型':<20} {'MAE':>8} {'RMSE':>8} {'R²':>8}"
    print(hdr)
    print("  " + "─" * (len(hdr) - 2))
    for r in sorted(valid_results, key=lambda x: -x['R2']):
        print(f"  {r['exp_name']:<22} {r['n_samples']:>5} {r['n_features']:>5} "
              f"{r['best_model']:<20} {r['MAE']:>8.4f} {r['RMSE']:>8.4f} {r['R2']:>8.4f}")

    overall_best = max(valid_results, key=lambda r: r['R2'])
    print(f"\n  ★ 综合最优实验: {overall_best['exp_name']} "
          f"(R²={overall_best['R2']:.4f})")

    # ---- final test evaluation on best experiment ----
    test_result = evaluate_on_test(overall_best, data)
    if test_result is not None:
        print("\n" + "=" * 65)
        print(f"最终测试集独立评估 — {overall_best['exp_name']} "
              f"({test_result['n_test']} 样本，训练期间从未接触)")
        print("=" * 65)
        print(f"  模型:  {test_result['model_name']}")
        print(f"  MAE  = {test_result['MAE']:.4f}")
        print(f"  RMSE = {test_result['RMSE']:.4f}")
        print(f"  R²   = {test_result['R2']:.4f}")

    # ---- per-experiment model breakdown ----
    print("\n" + "=" * 65)
    print("各实验所有模型得分（按 R² 排序）")
    print("=" * 65)
    for r in valid_results:
        print(f"\n  [{r['exp_name']}]")
        print(f"  {'模型':<20} {'MAE':>8} {'RMSE':>8} {'R²':>8}")
        print("  " + "─" * 48)
        for mr in sorted(r['all_model_results'], key=lambda x: -x['R2_mean']):
            marker = " ★" if mr['model_name'] == r['best_model'] else "  "
            print(f"  {mr['model_name']:<20} "
                  f"{mr['MAE_mean']:>8.4f} {mr['RMSE_mean']:>8.4f} "
                  f"{mr['R2_mean']:>8.4f}{marker}")

    # ---- plots ----
    plot_experiment_comparison(valid_results, save_dir=OUTPUT_DIR)
    plot_best_experiment(overall_best, save_dir=OUTPUT_DIR)

    # ---- feature importance ----
    save_feature_importance(valid_results, save_dir=OUTPUT_DIR)

    # ---- save CSV (one row per experiment × model) ----
    rows = []
    for r in sorted(valid_results, key=lambda x: -x['R2']):
        for mr in sorted(r['all_model_results'], key=lambda x: -x['R2_mean']):
            rows.append({
                'experiment':  r['exp_name'],
                'n_samples':   r['n_samples'],
                'n_features':  r['n_features'],
                'model':       mr['model_name'],
                'is_best':     mr['model_name'] == r['best_model'],
                'eval':        'CV_train',
                'MAE':         round(mr['MAE_mean'],  4),
                'MAE_std':     round(mr['MAE_std'],   4),
                'RMSE':        round(mr['RMSE_mean'], 4),
                'RMSE_std':    round(mr['RMSE_std'],  4),
                'R2':          round(mr['R2_mean'],   4),
                'R2_std':      round(mr['R2_std'],    4),
            })
    if test_result is not None:
        rows.append({
            'experiment':  overall_best['exp_name'],
            'n_samples':   test_result['n_test'],
            'n_features':  overall_best['n_features'],
            'model':       test_result['model_name'],
            'is_best':     True,
            'eval':        'holdout_test',
            'MAE':         round(test_result['MAE'],  4),
            'MAE_std':     '',
            'RMSE':        round(test_result['RMSE'], 4),
            'RMSE_std':    '',
            'R2':          round(test_result['R2'],   4),
            'R2_std':      '',
        })
    csv_path = os.path.join(OUTPUT_DIR, 'experiment_summary.csv')
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"\n汇总表已保存: {csv_path}")

    return results
