"""
SISSO Regressor - Python Implementation
========================================
Translated from MATLAB code by Paul Gasper, NREL

SISSO (Sure-Independence Screening -> Sparsifying Operator):
R. Ouyang, S. Curtarolo, E. Ahmetcik et al., Phys. Rev. Mater.2, 083802 (2018)
R. Ouyang, E. Ahmetcik, C. Carbogno, M. Scheffler, and L. M. Ghiringhelli, 
J. Phys.: Mater. 2, 024002 (2019).
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Optional, Dict
from itertools import combinations, product as cartesian_product
from dataclasses import dataclass, field
import warnings


@dataclass
class SissoRegressor:
    """
    SISSO (Sure-Independence Screening and Sparsifying Operator) Regressor.
    
    This algorithm combines:
    1. SIS (Sure Independence Screening): Selects features most correlated 
       with the residuals
    2. L0 regularization: Exhaustively searches combinations of selected 
       features for the best sparse model
    
    Parameters
    ----------
    n_nonzero_coefs : int
        Maximum number of non-zero coefficients / model dimension
    n_features_per_sis_iter : int
        Number of features collected per SIS step
    all_l0_combinations : bool
        If True, check all combinations of SIS-collected features in L0 step.
        If False, neglect combinations from the same SIS step.
    """
    n_nonzero_coefs: int = 1
    n_features_per_sis_iter: int = 1
    all_l0_combinations: bool = True
    
    # Internal properties (set during fitting)
    coefs_: np.ndarray = field(default=None, init=False, repr=False)
    coefs_standardized_: np.ndarray = field(default=None, init=False, repr=False)
    intercept_: float = field(default=None, init=False, repr=False)
    
    list_of_coefs_: List[np.ndarray] = field(default_factory=list, init=False, repr=False)
    list_of_nonzero_coefs_: List[np.ndarray] = field(default_factory=list, init=False, repr=False)
    list_of_intercepts_: List[float] = field(default_factory=list, init=False, repr=False)
    
    rmses_: List[float] = field(default_factory=list, init=False, repr=False)
    
    selected_indices_sis_: List[np.ndarray] = field(default_factory=list, init=False, repr=False)
    unselected_indices_sis_: np.ndarray = field(default=None, init=False, repr=False)
    selected_indices_l0_: List[np.ndarray] = field(default_factory=list, init=False, repr=False)
    selected_indices_current_: np.ndarray = field(default=None, init=False, repr=False)
    
    means_: np.ndarray = field(default=None, init=False, repr=False)
    scales_: np.ndarray = field(default=None, init=False, repr=False)
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'SissoRegressor':
        """
        Fit the SISSO regressor.
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix (n_samples, n_features)
        y : np.ndarray
            Target vector (n_samples,)
        
        Returns
        -------
        self
        """
        X = np.asarray(X)
        y = np.asarray(y).ravel()
        
        # Validate parameters
        self._check_params(X.shape[1])
        
        # Initialize
        self.unselected_indices_sis_ = np.arange(X.shape[1])
        self.list_of_coefs_ = []
        self.list_of_nonzero_coefs_ = []
        self.list_of_intercepts_ = []
        self.rmses_ = []
        self.selected_indices_sis_ = []
        self.selected_indices_l0_ = []
        
        # Standardize input features
        self._set_means_and_scales(X)
        X_std = self._standardize_data(X)
        
        # Center response variable
        y_mean = np.mean(y)
        y_centered = y - y_mean
        
        # Suppress warnings for rank-deficient matrices
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            
            for iter_idx in range(self.n_nonzero_coefs):
                # Calculate residuals
                if iter_idx == 0:
                    residuals = y_centered
                else:
                    residuals = y_centered - self._predict_from_standardized(X_std)
                
                # SIS step: find n_features_per_sis_iter features closest to residuals
                n_closest_indices, best_projection_score = self._sis(X_std, residuals)
                self.selected_indices_sis_.append(n_closest_indices)
                
                # L0 step (exhaustive search for best combination)
                if iter_idx == 0:
                    # First iteration: simple projection
                    self.coefs_standardized_ = np.array([best_projection_score / len(y)])
                    self.selected_indices_current_ = np.array([n_closest_indices[0]])
                    rmse = np.sqrt(np.mean((y_centered - self._predict_from_standardized(X_std)) ** 2))
                else:
                    # L0 regularization
                    self.coefs_standardized_, self.selected_indices_current_, rmse = \
                        self._exhaustive_regularization(X_std, y_centered, self.selected_indices_sis_)
                
                # Transform standardized coefs to original scale
                coefs_orig, intercept_orig = self._get_nonstandardized_coefs(
                    self.coefs_standardized_, y_mean
                )
                
                # Store results
                self.coefs_ = np.zeros(X.shape[1])
                self.coefs_[self.selected_indices_current_] = coefs_orig
                self.intercept_ = intercept_orig
                
                self.list_of_nonzero_coefs_.append(coefs_orig)
                self.list_of_coefs_.append(self.coefs_.copy())
                self.list_of_intercepts_.append(intercept_orig)
                self.selected_indices_l0_.append(self.selected_indices_current_.copy())
                self.rmses_.append(rmse)
        
        return self
    
    def predict(self, X: np.ndarray, dim: int = None) -> np.ndarray:
        """
        Predict using the fitted SISSO model.
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix (n_samples, n_features)
        dim : int, optional
            Model dimension to use. Default is n_nonzero_coefs.
        
        Returns
        -------
        y_pred : np.ndarray
            Predicted values
        """
        X = np.asarray(X)
        
        if dim is None:
            dim = self.n_nonzero_coefs
        
        # Get indices for this dimension (0-indexed in list)
        dim_idx = dim - 1
        selected_indices = self.selected_indices_l0_[dim_idx]
        coefs = self.list_of_nonzero_coefs_[dim_idx]
        intercept = self.list_of_intercepts_[dim_idx]
        
        # Prediction
        X_model = X[:, selected_indices]
        y_pred = intercept + X_model @ coefs
        
        return y_pred
    
    def get_selected_features(self, dim: int = None) -> np.ndarray:
        """
        Get indices of selected features for a given model dimension.
        
        Parameters
        ----------
        dim : int, optional
            Model dimension. Default is n_nonzero_coefs.
        
        Returns
        -------
        np.ndarray
            Indices of selected features
        """
        if dim is None:
            dim = self.n_nonzero_coefs
        return self.selected_indices_l0_[dim - 1]
    
    def _check_params(self, n_features: int):
        """Validate parameters."""
        if n_features < self.n_nonzero_coefs * self.n_features_per_sis_iter:
            raise ValueError(
                f"n_nonzero_coefs * n_features_per_sis_iter ({self.n_nonzero_coefs * self.n_features_per_sis_iter}) "
                f"is larger than the number of features ({n_features}). "
                "Choose smaller values."
            )
    
    def _set_means_and_scales(self, X: np.ndarray):
        """Store mean and std of X."""
        self.means_ = np.mean(X, axis=0)
        self.scales_ = np.std(X, axis=0, ddof=0)
        # Avoid division by zero
        self.scales_[self.scales_ == 0] = 1.0
    
    def _standardize_data(self, X: np.ndarray) -> np.ndarray:
        """Standardize all columns of X."""
        return (X - self.means_) / self.scales_
    
    def _predict_from_standardized(self, X_std: np.ndarray) -> np.ndarray:
        """Predict from standardized data using current coefficients."""
        return X_std[:, self.selected_indices_current_] @ self.coefs_standardized_
    
    def _sis(self, X_std: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Sure Independence Screening step.
        
        Finds the n_features_per_sis_iter features most correlated with 
        the residuals (or response for first iteration).
        
        Returns
        -------
        n_closest_indices : np.ndarray
            Indices of selected features
        best_projection_score : float
            Projection score of the best feature
        """
        # Only consider unselected features
        X_remaining = X_std[:, self.unselected_indices_sis_]
        
        # Projection scores (correlation proxy)
        projection_scores = y @ X_remaining
        abs_projection_scores = np.abs(projection_scores)
        
        # Sort by absolute projection score (descending)
        sorted_indices = np.argsort(abs_projection_scores)[::-1]
        n_closest = sorted_indices[:self.n_features_per_sis_iter]
        
        best_projection_score = projection_scores[n_closest[0]]
        
        # Map back to original indices
        n_closest_original = self.unselected_indices_sis_[n_closest]
        
        # Update unselected indices
        mask = np.ones(len(self.unselected_indices_sis_), dtype=bool)
        mask[n_closest] = False
        self.unselected_indices_sis_ = self.unselected_indices_sis_[mask]
        
        return n_closest_original, best_projection_score
    
    def _exhaustive_regularization(self, X_std: np.ndarray, y: np.ndarray,
                                     list_of_sis_indices: List[np.ndarray]
                                     ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        L0 regularization via exhaustive search.
        
        Exhaustively searches all combinations of SIS-selected features
        to find the best model.
        
        Returns
        -------
        coefs_standardized : np.ndarray
            Optimal coefficients
        selected_indices : np.ndarray
            Indices of selected features
        rmse : float
            Root mean square error
        """
        n_samples = X_std.shape[0]
        n_dims = len(list_of_sis_indices)
        
        # Generate all combinations to check
        if self.all_l0_combinations:
            # All combinations from the pooled SIS indices
            all_sis_indices = np.concatenate(list_of_sis_indices)
            all_combinations = list(combinations(all_sis_indices, n_dims))
        else:
            # Cartesian product of SIS indices from each iteration
            all_combinations = list(cartesian_product(*[list(idx) for idx in list_of_sis_indices]))
        
        # Search for best combination
        best_square_error = np.sum(y ** 2)
        best_coefs = None
        best_indices = None
        
        for combo in all_combinations:
            combo = np.array(combo)
            X_combo = X_std[:, combo]
            
            # Least squares fit
            try:
                coefs, residuals, rank, s = np.linalg.lstsq(X_combo, y, rcond=None)
                y_pred = X_combo @ coefs
                square_error = np.sum((y - y_pred) ** 2)
                
                if square_error < best_square_error:
                    best_square_error = square_error
                    best_coefs = coefs
                    best_indices = combo
            except np.linalg.LinAlgError:
                continue
        
        rmse = np.sqrt(best_square_error / n_samples)
        
        return best_coefs, best_indices, rmse
    
    def _get_nonstandardized_coefs(self, coefs_std: np.ndarray, 
                                     intercept_std: float) -> Tuple[np.ndarray, float]:
        """
        Transform coefficients from standardized to original scale.
        
        Returns
        -------
        coefs_orig : np.ndarray
            Coefficients for original features
        intercept_orig : float
            Intercept for original features
        """
        selected = self.selected_indices_current_
        coefs_orig = coefs_std / self.scales_[selected]
        intercept_orig = intercept_std - np.sum(
            self.means_[selected] / self.scales_[selected] * coefs_std
        )
        return coefs_orig, intercept_orig
    
    def print_models(self, feature_names: List[str] = None):
        """
        Print all fitted models.
        
        Parameters
        ----------
        feature_names : list of str, optional
            Names of features
        """
        print(f"{'RMSE':>14s} {'Model':>16s}")
        for dim in range(1, self.n_nonzero_coefs + 1):
            model_str = self._get_model_string(feature_names, dim)
            print(model_str)
        print()
    
    def _get_model_string(self, feature_names: List[str], dim: int) -> str:
        """Create a string representation of a model."""
        dim_idx = dim - 1
        coefs = self.list_of_nonzero_coefs_[dim_idx]
        intercept = self.list_of_intercepts_[dim_idx]
        selected = self.selected_indices_l0_[dim_idx]
        rmse = self.rmses_[dim_idx]
        
        model_str = f"{dim}D: \t{rmse:8.6f}\t{intercept:.3f} "
        
        for i, (idx, coef) in enumerate(zip(selected, coefs)):
            sign = '+' if coef >= 0 else '-'
            if feature_names is not None:
                name = feature_names[idx]
            else:
                name = f"x{idx}"
            model_str += f"{sign} {abs(coef):.3f} {name} "
        
        return model_str


def fssisso(X: pd.DataFrame, y: np.ndarray,
            n_nonzero_coefs: int, n_features_per_sis_iter: int,
            idx_selected: np.ndarray = None) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Feature selection using SISSO algorithm.
    
    Parameters
    ----------
    X : pd.DataFrame
        Feature table
    y : np.ndarray
        Target variable
    n_nonzero_coefs : int
        Number of features to select (model dimension)
    n_features_per_sis_iter : int
        Features per SIS iteration
    idx_selected : np.ndarray, optional
        Pre-selected indices (for testing phase)
    
    Returns
    -------
    X_selected : pd.DataFrame
        Table with selected features
    idx_selected : np.ndarray
        Indices of selected features
    """
    if idx_selected is None:
        # Training: run SISSO
        sisso = SissoRegressor(
            n_nonzero_coefs=n_nonzero_coefs,
            n_features_per_sis_iter=n_features_per_sis_iter,
            all_l0_combinations=True
        )
        sisso.fit(X.values, y)
        idx_selected = sisso.get_selected_features(n_nonzero_coefs)
    
    # Select features
    selected_cols = [X.columns[i] for i in idx_selected]
    X_selected = X.iloc[:, idx_selected].copy()
    X_selected.columns = selected_cols
    
    return X_selected, idx_selected
