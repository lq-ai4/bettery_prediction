"""
Regression Pipeline - Python Implementation
=============================================
Translated from MATLAB code by Paul Gasper, NREL

Flexible machine-learning pipeline for regression with support for:
- Feature transformation sequences
- Multiple estimators (Linear, GPR, Random Forest)
- Cross-validation by series
- Automatic hyperparameter storage for test-time use
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Optional, Union, Dict, Any, Callable
from dataclasses import dataclass, field
from copy import deepcopy

# Sklearn imports
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, Matern, ConstantKernel
from sklearn.ensemble import RandomForestRegressor, BaggingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Local imports - handle both package and direct imports
try:
    from .utils import (
        Prediction, CVPartSeries, 
        select_frequency, fscorr, select_only_zreal_zimag,
        evenly_weight_data_series, generate_features_statistical,
        normalize_zscore, normalize_rescale
    )
    from .sisso import fssisso, SissoRegressor
except ImportError:
    from utils import (
        Prediction, CVPartSeries, 
        select_frequency, fscorr, select_only_zreal_zimag,
        evenly_weight_data_series, generate_features_statistical,
        normalize_zscore, normalize_rescale
    )
    from sisso import fssisso, SissoRegressor


class RegressionPipeline:
    """
    Flexible machine-learning pipeline for regression.
    
    Handles common ML steps: feature engineering, normalization, 
    feature selection, model training, and prediction.
    
    Parameters
    ----------
    estimator : str or object
        Estimator type: 'linear', 'gpr', 'rf', or a sklearn-compatible estimator
    feature_transformation_sequence : list of str
        List of feature transformation function names
    feature_transformation_fixed_hyp : list of dict
        Fixed hyperparameters for each transformation step
    model_kwargs : dict
        Additional arguments for the estimator
    compact_model : bool
        Whether to compact the model after training (not implemented)
    sample_weights : np.ndarray
        Sample weights for training
    
    Attributes
    ----------
    model_ : object
        Trained model
    feature_vars_ : list
        Feature variable names after transformation
    target_var_ : str
        Target variable name
    transformation_trained_hyp_ : list of dict
        Learned hyperparameters from each transformation step
    """
    
    # Mapping of transformation names to functions
    TRANSFORM_FUNCS = {
        'normalize_zscore': 'normalize_zscore',
        'normalize_rescale': 'normalize_rescale',
        'select_frequency': 'select_frequency',
        'fscorr': 'fscorr',
        'fssisso': 'fssisso',
        'select_only_zreal_zimag': 'select_only_zreal_zimag',
        'generate_features_statistical': 'generate_features_statistical',
        'generate_features_pca': 'generate_features_pca',
    }
    
    def __init__(self,
                 estimator: Union[str, Any] = 'linear',
                 feature_transformation_sequence: List[str] = None,
                 feature_transformation_fixed_hyp: List[Dict] = None,
                 model_kwargs: Dict = None,
                 compact_model: bool = False,
                 sample_weights: np.ndarray = None):
        
        self.estimator_type = estimator
        self.feature_transformation_sequence = feature_transformation_sequence or []
        self.feature_transformation_fixed_hyp = feature_transformation_fixed_hyp or []
        self.model_kwargs = model_kwargs or {}
        self.compact_model = compact_model
        self.sample_weights = sample_weights
        
        # Ensure fixed_hyp has same length as sequence
        while len(self.feature_transformation_fixed_hyp) < len(self.feature_transformation_sequence):
            self.feature_transformation_fixed_hyp.append({})
        
        # Initialize trained hyperparameters
        self.transformation_trained_hyp_ = [None] * len(self.feature_transformation_sequence)
        
        # Model and metadata
        self.model_ = None
        self.feature_vars_ = None
        self.target_var_ = None
    
    def _create_estimator(self):
        """Create the underlying estimator."""
        if isinstance(self.estimator_type, str):
            if self.estimator_type == 'linear':
                return LinearRegression(**self.model_kwargs)
            elif self.estimator_type == 'ridge':
                return Ridge(**self.model_kwargs)
            elif self.estimator_type == 'lasso':
                return Lasso(**self.model_kwargs)
            elif self.estimator_type == 'gpr':
                # Default GPR kernel
                kernel = self.model_kwargs.pop('kernel', None)
                if kernel is None:
                    kernel = ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1)
                return GaussianProcessRegressor(kernel=kernel, **self.model_kwargs)
            elif self.estimator_type == 'rf':
                # Random Forest with bagging
                return RandomForestRegressor(
                    n_estimators=self.model_kwargs.pop('n_estimators', 100),
                    **self.model_kwargs
                )
            else:
                raise ValueError(f"Unknown estimator type: {self.estimator_type}")
        else:
            # Assume it's a sklearn-compatible estimator
            return deepcopy(self.estimator_type)
    
    def train(self, X: pd.DataFrame, Y: pd.DataFrame,
              series_idx: np.ndarray = None) -> Tuple['RegressionPipeline', Prediction]:
        """
        Train the pipeline.
        
        Parameters
        ----------
        X : pd.DataFrame
            Feature table
        Y : pd.DataFrame
            Target table (single column)
        series_idx : np.ndarray, optional
            Series indices for each sample
        
        Returns
        -------
        self : RegressionPipeline
            Trained pipeline
        P_train : Prediction
            Training predictions and statistics
        """
        assert Y.shape[1] == 1, "RegressionPipeline only supports 1D targets"
        assert len(X) == len(Y), "X and Y must have same number of rows"
        
        if series_idx is None:
            series_idx = np.ones(len(X), dtype=int)
        
        # Feature transformation sequence
        X_t, trained_hyp = self._run_feature_transformation_sequence(
            X, Y, is_training=True
        )
        self.transformation_trained_hyp_ = trained_hyp
        
        # Store variable names
        self.feature_vars_ = list(X_t.columns)
        self.target_var_ = Y.columns[0]
        
        # Create and train model
        self.model_ = self._create_estimator()
        
        # Handle sample weights
        if self.sample_weights is not None:
            weights = self.sample_weights
        else:
            weights = None
        
        # Fit model
        if weights is not None and hasattr(self.model_, 'fit'):
            try:
                self.model_.fit(X_t.values, Y.values.ravel(), sample_weight=weights)
            except TypeError:
                # Model doesn't support sample_weight
                self.model_.fit(X_t.values, Y.values.ravel())
        else:
            self.model_.fit(X_t.values, Y.values.ravel())
        
        # Generate training predictions
        P_train = self._predict_transformed(X_t, Y, series_idx)
        
        return self, P_train
    
    def predict(self, X: pd.DataFrame, Y: pd.DataFrame = None,
                series_idx: np.ndarray = None) -> Prediction:
        """
        Generate predictions after feature transformation.
        
        Parameters
        ----------
        X : pd.DataFrame
            Feature table
        Y : pd.DataFrame, optional
            Target table for comparison
        series_idx : np.ndarray, optional
            Series indices
        
        Returns
        -------
        P : Prediction
            Prediction results
        """
        if series_idx is None:
            series_idx = np.ones(len(X), dtype=int)
        
        # Transform features
        X_t, _ = self._run_feature_transformation_sequence(X, Y, is_training=False)
        
        # Predict
        return self._predict_transformed(X_t, Y, series_idx)
    
    def _predict_transformed(self, X_t: pd.DataFrame, Y: pd.DataFrame = None,
                              series_idx: np.ndarray = None) -> Prediction:
        """Generate predictions on transformed features."""
        if series_idx is None:
            series_idx = np.ones(len(X_t), dtype=int)
        
        # Make prediction
        y_pred = self.model_.predict(X_t.values)
        
        # Create prediction DataFrame
        pred_cols = [f"{self.target_var_}Pred"]
        pred_data = y_pred.reshape(-1, 1)
        
        # Add uncertainty if available (GPR)
        if hasattr(self.model_, 'predict') and isinstance(self.model_, GaussianProcessRegressor):
            try:
                y_pred, y_std = self.model_.predict(X_t.values, return_std=True)
                pred_data = np.column_stack([y_pred, y_std])
                pred_cols = [f"{self.target_var_}Pred", f"{self.target_var_}PredStd"]
            except:
                pass
        
        Y_pred = pd.DataFrame(pred_data, columns=pred_cols, index=X_t.index)
        
        return Prediction(X_t, Y_pred, Y, series_idx)
    
    def traintest(self, X: pd.DataFrame, Y: pd.DataFrame,
                  split: Union[CVPartSeries, np.ndarray],
                  series_idx: np.ndarray = None) -> Tuple['RegressionPipeline', Prediction, Prediction]:
        """
        Train and test on defined splits.
        
        Parameters
        ----------
        X : pd.DataFrame
            Feature data
        Y : pd.DataFrame
            Target data
        split : CVPartSeries or np.ndarray
            Data splitter or boolean mask for test data
        series_idx : np.ndarray, optional
            Series indices
        
        Returns
        -------
        self : RegressionPipeline
        P_train : Prediction
        P_test : Prediction
        """
        if series_idx is None:
            series_idx = np.ones(len(X), dtype=int)
        
        # Get train/test masks
        if isinstance(split, np.ndarray) and split.dtype == bool:
            mask_train = ~split
            mask_test = split
        else:
            mask_train = split.training(0)
            mask_test = split.test(0)
        
        # Train
        X_train = X.loc[mask_train].copy()
        Y_train = Y.loc[mask_train].copy()
        self, P_train = self.train(X_train, Y_train, series_idx[mask_train])
        
        # Test
        X_test = X.loc[mask_test].copy()
        Y_test = Y.loc[mask_test].copy()
        P_test = self.predict(X_test, Y_test, series_idx[mask_test])
        
        return self, P_train, P_test
    
    def crossvalidate(self, X: pd.DataFrame, Y: pd.DataFrame,
                      split: CVPartSeries,
                      series_idx: np.ndarray = None
                      ) -> Tuple['RegressionPipeline', Prediction, List['RegressionPipeline'], Prediction]:
        """
        Cross-validate on various splits.
        
        Parameters
        ----------
        X : pd.DataFrame
            Feature data
        Y : pd.DataFrame
            Target data
        split : CVPartSeries
            Data splitter
        series_idx : np.ndarray, optional
            Series indices
        
        Returns
        -------
        self : RegressionPipeline
            Pipeline trained on all data
        P_train : Prediction
            Training results on all data
        pipes_cv : list of RegressionPipeline
            Pipelines from each fold
        P_cv : Prediction
            Combined cross-validation results
        """
        if series_idx is None:
            series_idx = np.ones(len(X), dtype=int)
        
        # Reset index for consistent indexing
        X = X.reset_index(drop=True)
        Y = Y.reset_index(drop=True)
        
        # Train on entire dataset
        self, P_train = self.train(X, Y, series_idx)
        
        # Cross-validation
        n_folds = split.NumTestSets
        y_pred_cv = np.zeros((len(Y), 1))
        folds = np.zeros(len(Y), dtype=int)
        pipes_cv = []
        
        for fold in range(n_folds):
            # Create a copy of the pipeline for this fold
            pipe_fold = RegressionPipeline(
                estimator=self.estimator_type,
                feature_transformation_sequence=self.feature_transformation_sequence.copy(),
                feature_transformation_fixed_hyp=deepcopy(self.feature_transformation_fixed_hyp),
                model_kwargs=self.model_kwargs.copy(),
                sample_weights=None  # Will be recalculated
            )
            
            # Get masks
            mask_train = split.training(fold)
            mask_test = split.test(fold)
            
            # Handle sample weights for this fold
            if self.sample_weights is not None or 'Weights' in str(self.model_kwargs):
                weights = evenly_weight_data_series(series_idx[mask_train])
                pipe_fold.sample_weights = weights
            
            # Train on this fold
            X_train = X.loc[mask_train].copy()
            Y_train = Y.loc[mask_train].copy()
            pipe_fold, _ = pipe_fold.train(X_train, Y_train, series_idx[mask_train])
            
            # Test on held-out data
            X_test = X.loc[mask_test].copy()
            Y_test = Y.loc[mask_test].copy()
            P_test = pipe_fold.predict(X_test, Y_test, series_idx[mask_test])
            
            # Store predictions
            y_pred_cv[mask_test, 0] = P_test.YPred.iloc[:, 0].values
            folds[mask_test] = fold + 1
            pipes_cv.append(pipe_fold)
        
        # Create combined CV prediction
        Y_pred_cv = pd.DataFrame(y_pred_cv, columns=[f"{self.target_var_}Pred"])
        P_cv = Prediction(X, Y_pred_cv, Y, series_idx, folds)
        
        return self, P_train, pipes_cv, P_cv
    
    def _run_feature_transformation_sequence(self, X: pd.DataFrame, Y: pd.DataFrame = None,
                                              is_training: bool = False
                                              ) -> Tuple[pd.DataFrame, List[Dict]]:
        """
        Apply feature transformation sequence.
        
        Parameters
        ----------
        X : pd.DataFrame
            Input features
        Y : pd.DataFrame, optional
            Target data (needed for some transformations during training)
        is_training : bool
            Whether this is training (learn parameters) or testing (use learned)
        
        Returns
        -------
        X_t : pd.DataFrame
            Transformed features
        trained_hyp : list of dict
            Learned hyperparameters for each step
        """
        X_t = X.copy()
        trained_hyp = [None] * len(self.feature_transformation_sequence)
        
        for step_idx, transform_name in enumerate(self.feature_transformation_sequence):
            fixed_hyp = self.feature_transformation_fixed_hyp[step_idx] or {}
            
            if is_training:
                # Training: learn parameters
                X_t, step_hyp = self._apply_transform_train(
                    transform_name, X_t, Y, fixed_hyp
                )
                trained_hyp[step_idx] = step_hyp
            else:
                # Testing: use learned parameters
                step_hyp = self.transformation_trained_hyp_[step_idx]
                X_t = self._apply_transform_test(
                    transform_name, X_t, fixed_hyp, step_hyp
                )
        
        return X_t, trained_hyp
    
    def _apply_transform_train(self, transform_name: str, X: pd.DataFrame,
                                Y: pd.DataFrame, fixed_hyp: Dict
                                ) -> Tuple[pd.DataFrame, Dict]:
        """Apply a transformation during training."""
        
        if transform_name == 'normalize_zscore':
            X_t, means, stds = normalize_zscore(X)
            return X_t, {'means': means, 'stds': stds}
        
        elif transform_name == 'normalize_rescale':
            X_t, xmin, xmax = normalize_rescale(X)
            return X_t, {'xmin': xmin, 'xmax': xmax}
        
        elif transform_name == 'select_frequency':
            idx_freq = fixed_hyp.get('idx_freq', fixed_hyp.get('idxFreq', 0))
            X_t = select_frequency(X, idx_freq)
            return X_t, {}
        
        elif transform_name == 'fscorr':
            y = Y.values.ravel() if Y is not None else fixed_hyp.get('y')
            n = fixed_hyp.get('n', 5)
            p = fixed_hyp.get('p', 0.95)
            X_t, idx_selected = fscorr(X, y, n, p)
            return X_t, {'idx_selected': idx_selected}
        
        elif transform_name == 'fssisso':
            y = Y.values.ravel() if Y is not None else fixed_hyp.get('y')
            n_nonzero = fixed_hyp.get('n_nonzero_coefs', fixed_hyp.get('nNonzeroCoeffs', 5))
            n_features_sis = fixed_hyp.get('n_features_per_sis_iter', 
                                            fixed_hyp.get('nFeaturesPerSisIter', 10))
            X_t, idx_selected = fssisso(X, y, n_nonzero, n_features_sis)
            return X_t, {'idx_selected': idx_selected}
        
        elif transform_name == 'select_only_zreal_zimag':
            X_t = select_only_zreal_zimag(X)
            return X_t, {}
        
        elif transform_name == 'generate_features_statistical':
            keep_prior = fixed_hyp.get('keep_prior_features', False)
            X_t = generate_features_statistical(X, keep_prior)
            return X_t, {}
        
        elif transform_name == 'generate_features_pca':
            n = fixed_hyp.get('n', 10)
            keep_prior = fixed_hyp.get('keep_prior_features', True)
            
            pca = PCA(n_components=n)
            x_pca = pca.fit_transform(X.values)
            
            new_cols = [f"pca{i+1}" for i in range(n)]
            X_pca = pd.DataFrame(x_pca, columns=new_cols, index=X.index)
            
            if keep_prior:
                X_t = pd.concat([X, X_pca], axis=1)
            else:
                X_t = X_pca
            
            return X_t, {'pca': pca, 'columns': X.columns.tolist()}
        
        else:
            raise ValueError(f"Unknown transformation: {transform_name}")
    
    def _apply_transform_test(self, transform_name: str, X: pd.DataFrame,
                               fixed_hyp: Dict, trained_hyp: Dict
                               ) -> pd.DataFrame:
        """Apply a transformation during testing."""
        
        trained_hyp = trained_hyp or {}
        
        if transform_name == 'normalize_zscore':
            X_t, _, _ = normalize_zscore(X, trained_hyp.get('means'), trained_hyp.get('stds'))
            return X_t
        
        elif transform_name == 'normalize_rescale':
            X_t, _, _ = normalize_rescale(X, trained_hyp.get('xmin'), trained_hyp.get('xmax'))
            return X_t
        
        elif transform_name == 'select_frequency':
            idx_freq = fixed_hyp.get('idx_freq', fixed_hyp.get('idxFreq', 0))
            return select_frequency(X, idx_freq)
        
        elif transform_name == 'fscorr':
            idx_selected = trained_hyp.get('idx_selected')
            X_t, _ = fscorr(X, None, None, None, idx_selected=idx_selected)
            return X_t
        
        elif transform_name == 'fssisso':
            idx_selected = trained_hyp.get('idx_selected')
            X_t, _ = fssisso(X, None, None, None, idx_selected=idx_selected)
            return X_t
        
        elif transform_name == 'select_only_zreal_zimag':
            return select_only_zreal_zimag(X)
        
        elif transform_name == 'generate_features_statistical':
            keep_prior = fixed_hyp.get('keep_prior_features', False)
            return generate_features_statistical(X, keep_prior)
        
        elif transform_name == 'generate_features_pca':
            pca = trained_hyp.get('pca')
            keep_prior = fixed_hyp.get('keep_prior_features', True)
            original_cols = trained_hyp.get('columns', X.columns.tolist())
            
            # Ensure column order matches training
            X_ordered = X[original_cols] if all(c in X.columns for c in original_cols) else X
            x_pca = pca.transform(X_ordered.values)
            
            n = x_pca.shape[1]
            new_cols = [f"pca{i+1}" for i in range(n)]
            X_pca = pd.DataFrame(x_pca, columns=new_cols, index=X.index)
            
            if keep_prior:
                return pd.concat([X, X_pca], axis=1)
            else:
                return X_pca
        
        else:
            raise ValueError(f"Unknown transformation: {transform_name}")
    
    def copy(self) -> 'RegressionPipeline':
        """Create a deep copy of this pipeline."""
        return deepcopy(self)


# =============================================================================
# Helper functions for creating common pipelines
# =============================================================================

def create_single_freq_pipeline(estimator: str = 'gpr', 
                                 idx_freq: int = 0,
                                 **model_kwargs) -> RegressionPipeline:
    """Create pipeline for single frequency feature selection."""
    return RegressionPipeline(
        estimator=estimator,
        feature_transformation_sequence=['normalize_zscore', 'select_frequency'],
        feature_transformation_fixed_hyp=[{}, {'idx_freq': idx_freq}],
        model_kwargs=model_kwargs
    )


def create_double_freq_pipeline(estimator: str = 'gpr',
                                 idx_freq: List[int] = [0, 1],
                                 **model_kwargs) -> RegressionPipeline:
    """Create pipeline for double frequency feature selection."""
    return RegressionPipeline(
        estimator=estimator,
        feature_transformation_sequence=['normalize_zscore', 'select_frequency'],
        feature_transformation_fixed_hyp=[{}, {'idx_freq': idx_freq}],
        model_kwargs=model_kwargs
    )


def create_fscorr_pipeline(estimator: str = 'gpr',
                            n: int = 5, p: float = 0.95,
                            **model_kwargs) -> RegressionPipeline:
    """Create pipeline with correlation-based feature selection."""
    return RegressionPipeline(
        estimator=estimator,
        feature_transformation_sequence=['normalize_zscore', 'fscorr'],
        feature_transformation_fixed_hyp=[{}, {'n': n, 'p': p}],
        model_kwargs=model_kwargs
    )


def create_sisso_pipeline(estimator: str = 'gpr',
                           n_nonzero_coefs: int = 5,
                           n_features_per_sis_iter: int = 10,
                           **model_kwargs) -> RegressionPipeline:
    """Create pipeline with SISSO feature selection."""
    return RegressionPipeline(
        estimator=estimator,
        feature_transformation_sequence=['normalize_zscore', 'fssisso'],
        feature_transformation_fixed_hyp=[{}, {
            'n_nonzero_coefs': n_nonzero_coefs,
            'n_features_per_sis_iter': n_features_per_sis_iter
        }],
        model_kwargs=model_kwargs
    )


def create_ecm_pipeline(estimator: str = 'gpr', **model_kwargs) -> RegressionPipeline:
    """Create pipeline for ECM parameters (no feature selection, just normalization)."""
    return RegressionPipeline(
        estimator=estimator,
        feature_transformation_sequence=['normalize_zscore'],
        feature_transformation_fixed_hyp=[{}],
        model_kwargs=model_kwargs
    )
