"""
EIS Regression Pipeline
========================

A flexible machine learning pipeline for battery capacity prediction
from Electrochemical Impedance Spectroscopy (EIS) data.

Translated from MATLAB code by Paul Gasper, NREL.

Features:
- Multiple feature selection methods (Single/Double Frequency, Correlation, SISSO)
- Support for ECM (Equivalent Circuit Model) parameters
- Multiple estimators (Linear, GPR, Random Forest)
- Cross-validation by battery series
- Automatic hyperparameter storage for test-time use

Usage:
------
>>> from eis_regression_pipeline import (
...     RegressionPipeline, CVPartSeries, Prediction,
...     create_single_freq_pipeline, create_ecm_pipeline
... )
>>> 
>>> # Load your data
>>> X, Y = load_data()  # EIS features and capacity
>>> series_idx = load_series_idx()  # Battery IDs
>>> 
>>> # Create and train pipeline
>>> pipeline = create_ecm_pipeline(estimator='gpr')
>>> cv_split = CVPartSeries(series_idx, 'Leaveout')
>>> pipe, P_train, pipes_cv, P_cv = pipeline.crossvalidate(X, Y, cv_split, series_idx)
>>> 
>>> print(f"CV MAE: {P_cv.fit_stats['mae']:.4f}")
"""

try:
    from .utils import (
        Prediction,
        CVPartSeries,
        select_frequency,
        fscorr,
        select_only_zreal_zimag,
        evenly_weight_data_series,
        generate_features_statistical,
        normalize_zscore,
        normalize_rescale,
    )

    from .sisso import (
        SissoRegressor,
        fssisso,
    )

    from .pipeline import (
        RegressionPipeline,
        create_single_freq_pipeline,
        create_double_freq_pipeline,
        create_fscorr_pipeline,
        create_sisso_pipeline,
        create_ecm_pipeline,
    )
except ImportError:
    from utils import (
        Prediction,
        CVPartSeries,
        select_frequency,
        fscorr,
        select_only_zreal_zimag,
        evenly_weight_data_series,
        generate_features_statistical,
        normalize_zscore,
        normalize_rescale,
    )

    from sisso import (
        SissoRegressor,
        fssisso,
    )

    from pipeline import (
        RegressionPipeline,
        create_single_freq_pipeline,
        create_double_freq_pipeline,
        create_fscorr_pipeline,
        create_sisso_pipeline,
        create_ecm_pipeline,
    )

__version__ = '1.0.0'
__author__ = 'Translated from MATLAB by Paul Gasper, NREL'

__all__ = [
    # Classes
    'Prediction',
    'CVPartSeries',
    'SissoRegressor',
    'RegressionPipeline',
    
    # Feature selection functions
    'select_frequency',
    'fscorr',
    'fssisso',
    'select_only_zreal_zimag',
    
    # Feature generation
    'generate_features_statistical',
    
    # Normalization
    'normalize_zscore',
    'normalize_rescale',
    
    # Utilities
    'evenly_weight_data_series',
    
    # Pipeline factories
    'create_single_freq_pipeline',
    'create_double_freq_pipeline',
    'create_fscorr_pipeline',
    'create_sisso_pipeline',
    'create_ecm_pipeline',
]
