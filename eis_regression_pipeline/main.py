"""
EIS Battery Capacity Prediction - Main Script
==============================================

This script demonstrates the complete workflow for predicting battery
capacity from EIS data using various feature selection methods.

Translated from MATLAB code by Paul Gasper, NREL.

Methods compared:
- Model 1A: All features (no selection)
- Model 1B: Single frequency selection
- Model 1C: Double frequency selection  
- Model 1D: Correlation-based feature selection (fscorr)
- Model 1E: SISSO feature selection
- Model 5: ECM parameters (physics-based)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import combinations
from typing import Dict, List, Tuple
import warnings
import time

# Import the pipeline components
from eis_regression_pipeline import (
    RegressionPipeline, CVPartSeries, Prediction,
    create_single_freq_pipeline, create_double_freq_pipeline,
    create_fscorr_pipeline, create_sisso_pipeline, create_ecm_pipeline,
    evenly_weight_data_series
)


def load_data(data_path: str = './data') -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """
    Load EIS data from CSV files.
    
    Expected file format:
    - train.csv / test.csv: First column is capacity (Y), rest are EIS features (X)
    - DensoData_EIS_parameters.csv: ECM parameters
    
    Returns
    -------
    X : pd.DataFrame
        Feature matrix (EIS data)
    Y : pd.DataFrame
        Target (capacity)
    series_idx : np.ndarray
        Series indices (battery IDs)
    """
    # Load training data
    train_data = pd.read_csv(f'{data_path}/train.csv')
    
    # First column is capacity
    Y = train_data.iloc[:, [0]]
    Y.columns = ['q']
    
    # Rest are features
    X = train_data.iloc[:, 1:]
    
    # Create series index (if not available, use dummy)
    # In real data, this should be loaded from the data file
    if 'seriesIdx' in train_data.columns:
        series_idx = train_data['seriesIdx'].values
    else:
        # Create dummy series index based on data patterns
        # This should be replaced with actual battery IDs
        n_samples = len(X)
        n_batteries = max(1, n_samples // 50)  # Assume ~50 samples per battery
        series_idx = np.repeat(np.arange(1, n_batteries + 1), 50)[:n_samples]
    
    return X, Y, series_idx


def load_ecm_data(data_path: str = './data') -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Load ECM parameters data."""
    ecm_data = pd.read_csv(f'{data_path}/DensoData_EIS_parameters.csv')
    
    # Assume first column is capacity (if combined) or separate file
    if 'q' in ecm_data.columns or 'Capacity' in ecm_data.columns:
        cap_col = 'q' if 'q' in ecm_data.columns else 'Capacity'
        Y = ecm_data[[cap_col]]
        Y.columns = ['q']
        X = ecm_data.drop(columns=[cap_col])
    else:
        # ECM parameters only, need to load Y separately
        X = ecm_data
        Y = None
    
    # Series index
    n_samples = len(X)
    n_batteries = max(1, n_samples // 50)
    series_idx = np.repeat(np.arange(1, n_batteries + 1), 50)[:n_samples]
    
    return X, Y, series_idx


def define_model_pipelines(estimator: str = 'gpr') -> Dict[str, RegressionPipeline]:
    """
    Define all model pipelines for comparison.
    
    Parameters
    ----------
    estimator : str
        'linear', 'gpr', or 'rf'
    
    Returns
    -------
    Dict[str, RegressionPipeline]
        Dictionary of named pipelines
    """
    pipelines = {}
    
    # Model 1A: All features (no selection)
    pipelines['Model_1A'] = RegressionPipeline(
        estimator=estimator,
        feature_transformation_sequence=['normalize_zscore'],
        feature_transformation_fixed_hyp=[{}]
    )
    
    # Model 1D: Correlation feature selection
    # Multiple configurations
    for n in range(1, 11):  # 1-10 features
        for p in [0.99, 0.95, 0.90, 0.80]:
            name = f'Model_1D_n{n}_p{int(p*100)}'
            pipelines[name] = create_fscorr_pipeline(estimator, n=n, p=p)
    
    # Model 1E: SISSO feature selection
    sisso_configs = [
        (2, 100), (3, 30), (4, 15), (5, 8), 
        (6, 5), (7, 3), (8, 2), (9, 2), (10, 2)
    ]
    for n_coefs, n_sis in sisso_configs:
        name = f'Model_1E_n{n_coefs}'
        pipelines[name] = create_sisso_pipeline(
            estimator, 
            n_nonzero_coefs=n_coefs,
            n_features_per_sis_iter=n_sis
        )
    
    # Model 5: ECM parameters (just normalization)
    pipelines['Model_5_ECM'] = create_ecm_pipeline(estimator)
    
    return pipelines


def define_single_freq_pipelines(estimator: str = 'gpr') -> Dict[str, RegressionPipeline]:
    """Define single frequency models (69 total)."""
    pipelines = {}
    for i in range(69):
        pipelines[f'Model_1B_{i}'] = create_single_freq_pipeline(estimator, idx_freq=i)
    return pipelines


def define_double_freq_pipelines(estimator: str = 'gpr') -> Dict[str, RegressionPipeline]:
    """Define double frequency models (C(69,2) = 2346 total)."""
    pipelines = {}
    freq_pairs = list(combinations(range(69), 2))
    for i, (f1, f2) in enumerate(freq_pairs):
        pipelines[f'Model_1C_{i}'] = create_double_freq_pipeline(estimator, idx_freq=[f1, f2])
    return pipelines


def fit_pipeline(pipeline: RegressionPipeline, 
                 X: pd.DataFrame, Y: pd.DataFrame,
                 cv_split: CVPartSeries, 
                 series_idx: np.ndarray) -> Dict:
    """
    Fit a single pipeline with cross-validation.
    
    Returns
    -------
    dict with keys: pipeline, P_train, P_cv, mae_train, mae_cv
    """
    try:
        pipe, P_train, pipes_cv, P_cv = pipeline.crossvalidate(X, Y, cv_split, series_idx)
        
        return {
            'pipeline': pipe,
            'P_train': P_train,
            'P_cv': P_cv,
            'mae_train': P_train.fit_stats['mae'],
            'mae_cv': P_cv.fit_stats['mae'],
            'rmse_train': P_train.fit_stats['rmse'],
            'rmse_cv': P_cv.fit_stats['rmse'],
            'r2_train': P_train.fit_stats['r2'],
            'r2_cv': P_cv.fit_stats['r2'],
        }
    except Exception as e:
        print(f"Error fitting pipeline: {e}")
        return None


def fit_all_pipelines(pipelines: Dict[str, RegressionPipeline],
                      X: pd.DataFrame, Y: pd.DataFrame,
                      cv_split: CVPartSeries,
                      series_idx: np.ndarray,
                      verbose: bool = True) -> pd.DataFrame:
    """
    Fit all pipelines and return results summary.
    
    Returns
    -------
    pd.DataFrame with columns: name, mae_train, mae_cv, rmse_cv, r2_cv
    """
    results = []
    n_total = len(pipelines)
    
    for i, (name, pipeline) in enumerate(pipelines.items()):
        if verbose:
            print(f"[{i+1}/{n_total}] Fitting {name}...", end=' ')
        
        start_time = time.time()
        result = fit_pipeline(pipeline, X, Y, cv_split, series_idx)
        elapsed = time.time() - start_time
        
        if result is not None:
            results.append({
                'name': name,
                'mae_train': result['mae_train'],
                'mae_cv': result['mae_cv'],
                'rmse_cv': result['rmse_cv'],
                'r2_cv': result['r2_cv'],
                'time_s': elapsed
            })
            if verbose:
                print(f"MAE_CV={result['mae_cv']:.4f} ({elapsed:.1f}s)")
        else:
            if verbose:
                print("FAILED")
    
    return pd.DataFrame(results)


def compare_methods(results_df: pd.DataFrame, save_path: str = None):
    """
    Create comparison plots and summary.
    """
    # Get best model from each category
    categories = {
        '1B (Single Freq)': results_df[results_df['name'].str.contains('1B')],
        '1C (Double Freq)': results_df[results_df['name'].str.contains('1C')],
        '1D (Correlation)': results_df[results_df['name'].str.contains('1D')],
        '1E (SISSO)': results_df[results_df['name'].str.contains('1E')],
        '5 (ECM)': results_df[results_df['name'].str.contains('ECM')],
    }
    
    summary = []
    for cat_name, cat_df in categories.items():
        if len(cat_df) > 0:
            best_idx = cat_df['mae_cv'].idxmin()
            best_row = cat_df.loc[best_idx]
            summary.append({
                'Category': cat_name,
                'Best Model': best_row['name'],
                'MAE_CV': best_row['mae_cv'],
                'RMSE_CV': best_row['rmse_cv'],
                'R2_CV': best_row['r2_cv'],
            })
    
    summary_df = pd.DataFrame(summary)
    print("\n" + "="*70)
    print("BEST MODELS BY CATEGORY")
    print("="*70)
    print(summary_df.to_string(index=False))
    
    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # MAE comparison
    ax1 = axes[0]
    x = range(len(summary_df))
    ax1.bar(x, summary_df['MAE_CV'], color=['#95a5a6', '#7f8c8d', '#5d6d7e', '#3498db', '#27ae60'])
    ax1.set_xticks(x)
    ax1.set_xticklabels(summary_df['Category'], rotation=45, ha='right')
    ax1.set_ylabel('MAE (Ah)')
    ax1.set_title('Cross-Validation MAE by Method')
    ax1.grid(axis='y', alpha=0.3)
    
    # R² comparison
    ax2 = axes[1]
    ax2.bar(x, summary_df['R2_CV'], color=['#95a5a6', '#7f8c8d', '#5d6d7e', '#3498db', '#27ae60'])
    ax2.set_xticks(x)
    ax2.set_xticklabels(summary_df['Category'], rotation=45, ha='right')
    ax2.set_ylabel('R²')
    ax2.set_title('Cross-Validation R² by Method')
    ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\nFigure saved to: {save_path}")
    
    plt.show()
    
    return summary_df


# =============================================================================
# Main execution
# =============================================================================

if __name__ == '__main__':
    print("="*70)
    print("EIS Battery Capacity Prediction Pipeline")
    print("="*70)
    
    # Configuration
    DATA_PATH = './data'
    ESTIMATOR = 'gpr'  # 'linear', 'gpr', or 'rf'
    RUN_ALL_FREQ_MODELS = False  # Set True to run all 2346 double-freq models
    
    warnings.filterwarnings('ignore')
    
    # Load data
    print("\n[1] Loading data...")
    try:
        X, Y, series_idx = load_data(DATA_PATH)
        print(f"    Loaded {len(X)} samples with {X.shape[1]} features")
        print(f"    {len(np.unique(series_idx))} unique batteries")
    except FileNotFoundError:
        print("    Data files not found. Creating synthetic data for demo...")
        # Create synthetic data for demonstration
        np.random.seed(42)
        n_samples = 500
        n_features = 276  # 69 freq * 4 (Zreal, Zimag, Zmag, Zphz)
        
        X = pd.DataFrame(
            np.random.randn(n_samples, n_features),
            columns=[f'Z{i}' for i in range(n_features)]
        )
        Y = pd.DataFrame({'q': np.random.randn(n_samples) * 0.5 + 2.5})
        series_idx = np.repeat(np.arange(1, 11), 50)  # 10 batteries
        print(f"    Created synthetic data: {n_samples} samples, {n_features} features")
    
    # Create CV split
    print("\n[2] Setting up cross-validation...")
    cv_split = CVPartSeries(series_idx, 'Leaveout')
    print(f"    Leave-one-out CV with {cv_split.NumTestSets} folds")
    
    # Define pipelines
    print(f"\n[3] Defining pipelines (estimator={ESTIMATOR})...")
    pipelines = define_model_pipelines(ESTIMATOR)
    print(f"    Defined {len(pipelines)} main pipelines")
    
    # Add frequency selection models if requested
    if RUN_ALL_FREQ_MODELS:
        pipelines.update(define_single_freq_pipelines(ESTIMATOR))
        pipelines.update(define_double_freq_pipelines(ESTIMATOR))
        print(f"    Total pipelines (with freq models): {len(pipelines)}")
    else:
        # Just add a few representative frequency models
        for i in [0, 25, 45, 68]:  # 4 single freq
            pipelines[f'Model_1B_{i}'] = create_single_freq_pipeline(ESTIMATOR, idx_freq=i)
        for f1, f2 in [(0, 25), (25, 45), (0, 68)]:  # 3 double freq
            pipelines[f'Model_1C_{f1}_{f2}'] = create_double_freq_pipeline(ESTIMATOR, idx_freq=[f1, f2])
        print(f"    Total pipelines: {len(pipelines)}")
    
    # Fit pipelines
    print("\n[4] Fitting pipelines...")
    results_df = fit_all_pipelines(pipelines, X, Y, cv_split, series_idx, verbose=True)
    
    # Compare results
    print("\n[5] Comparing results...")
    summary = compare_methods(results_df, save_path='method_comparison.png')
    
    # Save results
    results_df.to_csv('pipeline_results.csv', index=False)
    summary.to_csv('method_summary.csv', index=False)
    print("\nResults saved to: pipeline_results.csv, method_summary.csv")
    
    print("\n" + "="*70)
    print("DONE!")
    print("="*70)
