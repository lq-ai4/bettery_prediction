"""
EIS Regression Pipeline - Utility Functions
============================================
Translated from MATLAB code by Paul Gasper, NREL

Author: Translated to Python
Date: 2024
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Optional, Union, Dict, Any
from dataclasses import dataclass, field
from itertools import combinations, product


# =============================================================================
# Prediction Class
# =============================================================================

@dataclass
class Prediction:
    """
    Stores model inputs, predictions, and fit statistics.
    
    Automates calculation of fit statistics for data sets with 
    multiple separate data series.
    """
    X: pd.DataFrame
    YPred: pd.DataFrame
    Y: Optional[pd.DataFrame] = None
    series_idx: Optional[np.ndarray] = None
    folds: Optional[np.ndarray] = None
    
    # Computed properties
    r: np.ndarray = field(default=None, init=False)
    fit_stats: Dict[str, float] = field(default_factory=dict, init=False)
    fit_stats_series: pd.DataFrame = field(default=None, init=False)
    fit_stats_folds: pd.DataFrame = field(default=None, init=False)
    
    def __post_init__(self):
        if self.series_idx is None:
            self.series_idx = np.ones(len(self.X), dtype=int)
        
        if self.Y is not None and len(self.Y) > 0:
            # Calculate residuals
            y_true = self.Y.values.ravel()
            y_pred = self.YPred.iloc[:, 0].values
            self.r = y_true - y_pred
            
            # Calculate fit statistics
            self.fit_stats, self.fit_stats_series = self._calc_fit_stats()
            
            if self.folds is not None:
                _, self.fit_stats_folds = self._calc_fit_stats(use_folds=True)
    
    def _calc_fit_stats(self, use_folds: bool = False) -> Tuple[Dict, pd.DataFrame]:
        """Calculate MSD, MAE, MAPE, R2, MSE, RMSE, MaxAE."""
        y = self.Y.values.ravel()
        r = self.r
        
        if use_folds:
            group_idx = self.folds
        else:
            group_idx = self.series_idx
        
        unique_groups = np.unique(group_idx)
        
        # Overall statistics
        msd = np.mean(r)
        mae = np.mean(np.abs(r))
        
        # MAPE (handle division by zero)
        with np.errstate(divide='ignore', invalid='ignore'):
            percent_error = r / y
            percent_error = percent_error[np.isfinite(percent_error)]
        mape = np.mean(np.abs(percent_error)) if len(percent_error) > 0 else np.nan
        
        # R²
        ss_res = np.sum(r ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        
        # MSE, RMSE
        mse = np.mean(r ** 2)
        rmse = np.sqrt(mse)
        
        # Max absolute error
        maxae = np.max(np.abs(r))
        
        fit_stats = {
            'mae': mae, 'mape': mape, 'mse': mse, 
            'rmse': rmse, 'r2': r2, 'msd': msd, 'maxae': maxae
        }
        
        # Per-series/fold statistics
        stats_list = []
        for grp in unique_groups:
            mask = group_idx == grp
            y_grp = y[mask]
            r_grp = r[mask]
            
            msd_s = np.mean(r_grp)
            mae_s = np.mean(np.abs(r_grp))
            
            with np.errstate(divide='ignore', invalid='ignore'):
                pe_s = r_grp / y_grp
                pe_s = pe_s[np.isfinite(pe_s)]
            mape_s = np.mean(np.abs(pe_s)) if len(pe_s) > 0 else np.nan
            
            ss_res_s = np.sum(r_grp ** 2)
            ss_tot_s = np.sum((y_grp - np.mean(y_grp)) ** 2)
            r2_s = 1 - ss_res_s / ss_tot_s if ss_tot_s > 0 else np.nan
            
            mse_s = np.mean(r_grp ** 2)
            rmse_s = np.sqrt(mse_s)
            maxae_s = np.max(np.abs(r_grp))
            
            stats_list.append({
                'group_idx': grp, 'mae': mae_s, 'mape': mape_s,
                'mse': mse_s, 'rmse': rmse_s, 'r2': r2_s,
                'msd': msd_s, 'maxae': maxae_s
            })
        
        fit_stats_groups = pd.DataFrame(stats_list)
        
        return fit_stats, fit_stats_groups


# =============================================================================
# Cross-Validation Partition by Series
# =============================================================================

class CVPartSeries:
    """
    Like sklearn's GroupKFold, but splits data by data series.
    
    Useful for battery data where each cell is a separate series.
    """
    
    def __init__(self, series_idx: np.ndarray, cv_type: str = 'Leaveout', k: int = None):
        """
        Parameters
        ----------
        series_idx : np.ndarray
            Vector of series indices, denoting unique series each data point belongs to.
        cv_type : str
            Type of split: 'KFold', 'Holdout', or 'Leaveout'
        k : int, optional
            Number of folds (KFold) or percentage held out (Holdout)
        """
        self.series_idx = np.asarray(series_idx).ravel()
        self.cv_type = cv_type
        self.k = k
        
        self.unique_series = np.unique(series_idx)
        self.n_series = len(self.unique_series)
        
        if cv_type == 'Leaveout':
            self.n_splits = self.n_series
        elif cv_type == 'KFold':
            assert k is not None, "Must provide k for KFold"
            self.n_splits = k
        elif cv_type == 'Holdout':
            assert k is not None, "Must provide k for Holdout"
            self.n_splits = 1
        else:
            raise ValueError(f"Unknown cv_type: {cv_type}")
        
        # Pre-compute fold assignments for series
        self._setup_folds()
    
    def _setup_folds(self):
        """Set up fold assignments for each series."""
        if self.cv_type == 'Leaveout':
            # Each series is its own test fold
            self.series_folds = {s: i for i, s in enumerate(self.unique_series)}
        elif self.cv_type == 'KFold':
            # Distribute series across k folds
            self.series_folds = {s: i % self.k for i, s in enumerate(self.unique_series)}
        elif self.cv_type == 'Holdout':
            # Random split
            n_test = int(self.n_series * self.k)
            test_series = np.random.choice(self.unique_series, n_test, replace=False)
            self.series_folds = {s: 1 if s in test_series else 0 for s in self.unique_series}
    
    def training(self, fold: int) -> np.ndarray:
        """Return training mask for given fold."""
        if self.cv_type == 'Leaveout':
            test_series = self.unique_series[fold]
            train_series = self.unique_series[self.unique_series != test_series]
        elif self.cv_type == 'KFold':
            train_series = [s for s, f in self.series_folds.items() if f != fold]
        else:  # Holdout
            train_series = [s for s, f in self.series_folds.items() if f == 0]
        
        return np.isin(self.series_idx, train_series)
    
    def test(self, fold: int) -> np.ndarray:
        """Return test mask for given fold."""
        return ~self.training(fold)
    
    @property
    def NumTestSets(self) -> int:
        return self.n_splits


# =============================================================================
# Feature Selection Functions
# =============================================================================

def select_frequency(X: pd.DataFrame, idx_freq: Union[int, List[int], np.ndarray]) -> pd.DataFrame:
    """
    Select features at specific frequency indices.
    
    Assumes X has 276 columns: 69 Zreal + 69 Zimag + 69 Zmag + 69 Zphz
    
    Parameters
    ----------
    X : pd.DataFrame
        Feature table with EIS data
    idx_freq : int or array-like
        Frequency index/indices to select (0-based)
    
    Returns
    -------
    pd.DataFrame
        Selected features
    """
    idx_freq = np.atleast_1d(idx_freq).ravel()
    
    # Build indices for all 4 components (Zreal, Zimag, Zmag, Zphz)
    n_freq = 69  # Number of frequency points
    indices = []
    for offset in [0, 69, 138, 207]:
        indices.extend(offset + idx_freq)
    
    indices = np.array(indices)
    
    return X.iloc[:, indices].copy()


def fscorr(X: pd.DataFrame, y: np.ndarray, n: int, p: float,
           idx_selected: np.ndarray = None) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Sequentially select n features that are highly correlated with Y 
    but not correlated with one another.
    
    Algorithm by Greenback and Howey (DOI 10.1109/TII.2021.3106593).
    
    Parameters
    ----------
    X : pd.DataFrame
        Feature table
    y : np.ndarray
        Target variable
    n : int
        Number of features to select
    p : float
        Percentile cutoff for removing redundant features (0 to 1)
    idx_selected : np.ndarray, optional
        Pre-selected indices (for testing phase)
    
    Returns
    -------
    X_selected : pd.DataFrame
        Table with selected features
    idx_selected : np.ndarray
        Indices of selected features
    """
    x = X.values
    cols = X.columns.tolist()
    
    if idx_selected is None:
        # Training: select features
        p_percentile = p * 100
        idx_selected = []
        idx_remaining = list(range(x.shape[1]))
        
        for i_feature in range(n):
            if len(idx_remaining) == 0:
                print(f"Warning: No predictors left after selecting {i_feature} features")
                break
            
            # Correlation between remaining features and y
            x_remaining = x[:, idx_remaining]
            corr_xy = np.abs(np.array([np.corrcoef(x_remaining[:, j], y.ravel())[0, 1] 
                                        for j in range(x_remaining.shape[1])]))
            
            # Handle NaN correlations
            corr_xy = np.nan_to_num(corr_xy, nan=0.0)
            
            # Find maximum correlated feature
            idx_max = np.argmax(corr_xy)
            idx_selected.append(idx_remaining[idx_max])
            
            # Get the selected feature
            x_selected = x_remaining[:, idx_max]
            
            # Remove selected feature from remaining
            del idx_remaining[idx_max]
            x_remaining = np.delete(x_remaining, idx_max, axis=1)
            
            if len(idx_remaining) == 0:
                break
            
            # Remove features highly correlated with the selected one
            corr_xx = np.abs(np.array([np.corrcoef(x_selected, x_remaining[:, j])[0, 1]
                                        for j in range(x_remaining.shape[1])]))
            corr_xx = np.nan_to_num(corr_xx, nan=0.0)
            
            threshold = np.percentile(corr_xx, p_percentile)
            mask_keep = corr_xx < threshold
            
            # Update remaining indices
            temp_remaining = [idx_remaining[j] for j in range(len(idx_remaining)) if mask_keep[j]]
            idx_remaining = temp_remaining
            
            if len(idx_remaining) <= n - i_feature - 1:
                print(f"Warning: Not enough predictors left. Use higher p or fewer n.")
                break
        
        idx_selected = np.array(idx_selected)
    
    # Select features
    selected_cols = [cols[i] for i in idx_selected]
    X_selected = X.iloc[:, idx_selected].copy()
    X_selected.columns = selected_cols
    
    return X_selected, idx_selected


def select_only_zreal_zimag(X: pd.DataFrame) -> pd.DataFrame:
    """
    Select only Zreal and Zimag columns (first 138 columns).
    
    Parameters
    ----------
    X : pd.DataFrame
        Feature table with 276 columns
    
    Returns
    -------
    pd.DataFrame
        First 138 columns (Zreal + Zimag)
    """
    return X.iloc[:, :138].copy()


def evenly_weight_data_series(series_idx: np.ndarray) -> np.ndarray:
    """
    Evenly weight each data series in a dataset.
    
    Avoids the situation where short data series are not given 
    as much weight. Important for battery capacity fade where 
    cells that degrade quickly have fewer points.
    
    Parameters
    ----------
    series_idx : np.ndarray
        Series index for each data point
    
    Returns
    -------
    np.ndarray
        Weights for each data point (sum to dataset length)
    """
    series_idx = np.asarray(series_idx).ravel()
    n_total = len(series_idx)
    weights = np.ones(n_total)
    
    unique_series = np.unique(series_idx)
    n_series = len(unique_series)
    
    for s in unique_series:
        mask = series_idx == s
        n_this_series = np.sum(mask)
        weights[mask] = n_total / (n_series * n_this_series)
    
    return weights


# =============================================================================
# Feature Generation Functions
# =============================================================================

def generate_features_statistical(X: pd.DataFrame, 
                                   keep_prior_features: bool = False) -> pd.DataFrame:
    """
    Generate statistical features for Zreal, Zimag, Zmag, and Zphz.
    
    Statistics: variance, mean, median, IQR, MAD, MdAD, range
    
    Parameters
    ----------
    X : pd.DataFrame
        Feature table with 276 columns (69 per component)
    keep_prior_features : bool
        Whether to keep original features
    
    Returns
    -------
    pd.DataFrame
        Statistical features (28 columns, or 304 if keeping prior)
    """
    x = X.values
    w = x.shape[1] // 4  # 69 frequencies
    
    # Split into components
    x1 = x[:, :w]           # Zreal
    x2 = x[:, w:2*w]        # Zimag
    x3 = x[:, 2*w:3*w]      # Zmag
    x4 = x[:, 3*w:]         # Zphz
    
    def calc_stats(arr):
        """Calculate statistical features for an array."""
        return np.column_stack([
            np.var(arr, axis=1),           # variance
            np.mean(arr, axis=1),          # mean
            np.median(arr, axis=1),        # median
            np.percentile(arr, 75, axis=1) - np.percentile(arr, 25, axis=1),  # IQR
            np.mean(np.abs(arr - np.mean(arr, axis=1, keepdims=True)), axis=1),  # MAD
            np.median(np.abs(arr - np.median(arr, axis=1, keepdims=True)), axis=1),  # MdAD
            np.ptp(arr, axis=1)            # range
        ])
    
    x1_stats = calc_stats(x1)
    x2_stats = calc_stats(x2)
    x3_stats = calc_stats(x3)
    x4_stats = calc_stats(x4)
    
    x_new = np.hstack([x1_stats, x2_stats, x3_stats, x4_stats])
    
    # Generate column names
    stat_funcs = ['var', 'mean', 'median', 'IQR', 'MAD', 'MdAD', 'range']
    var_types = ['Zreal', 'Zimag', 'Zmag', 'Zphz']
    new_cols = [f"{stat}_{var}" for var in var_types for stat in stat_funcs]
    
    if keep_prior_features:
        x_new = np.hstack([x, x_new])
        new_cols = list(X.columns) + new_cols
    
    return pd.DataFrame(x_new, columns=new_cols, index=X.index)


# =============================================================================
# Normalization Functions
# =============================================================================

def normalize_zscore(X: pd.DataFrame, 
                      means: np.ndarray = None, 
                      stds: np.ndarray = None) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Z-score normalization.
    
    Parameters
    ----------
    X : pd.DataFrame
        Feature table
    means : np.ndarray, optional
        Pre-computed means (for testing)
    stds : np.ndarray, optional
        Pre-computed standard deviations (for testing)
    
    Returns
    -------
    X_norm : pd.DataFrame
        Normalized features
    means : np.ndarray
        Column means
    stds : np.ndarray
        Column standard deviations
    """
    x = X.values
    
    if means is None:
        means = np.mean(x, axis=0)
        stds = np.std(x, axis=0, ddof=0)
        # Avoid division by zero
        stds[stds == 0] = 1.0
    
    x_norm = (x - means) / stds
    
    return pd.DataFrame(x_norm, columns=X.columns, index=X.index), means, stds


def normalize_rescale(X: pd.DataFrame,
                       xmin: np.ndarray = None,
                       xmax: np.ndarray = None) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Min-max rescaling to [0, 1].
    
    Parameters
    ----------
    X : pd.DataFrame
        Feature table
    xmin : np.ndarray, optional
        Pre-computed minimums (for testing)
    xmax : np.ndarray, optional
        Pre-computed maximums (for testing)
    
    Returns
    -------
    X_norm : pd.DataFrame
        Normalized features
    xmin : np.ndarray
        Column minimums
    xmax : np.ndarray
        Column maximums
    """
    x = X.values
    
    if xmin is None:
        xmin = np.min(x, axis=0)
        xmax = np.max(x, axis=0)
    
    # Avoid division by zero
    denom = xmax - xmin
    denom[denom == 0] = 1.0
    
    x_norm = (x - xmin) / denom
    
    return pd.DataFrame(x_norm, columns=X.columns, index=X.index), xmin, xmax
