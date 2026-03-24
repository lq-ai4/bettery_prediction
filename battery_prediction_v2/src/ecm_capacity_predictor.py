"""
ecm_capacity_predictor.py — Backward-compatibility shim
========================================================

All logic has been moved to:
  src/features.py      — ECMFeatureBuilder, EISFeatureBuilder, load_data, …
  src/train_models.py  — build_models, run_experiment, evaluate_on_test, …

This file re-exports everything so that existing scripts/notebooks that
import from ecm_capacity_predictor continue to work without changes.

Preferred entry point going forward: python src/main.py
"""

# Re-export from new modules so existing imports don't break
from features import (
    ECMFeatureBuilder,
    EISFeatureBuilder,
    _build_fold_features,
    _probe_features,
    _extract_importance,
    load_data,
    DATA_DIR,
    PROJECT_DIR,
    OUTPUT_DIR,
    RANDOM_STATE,
    TRAIN_CSV,
    TEST_CSV,
    ECM_PARAMS_CSV,
    ECM_PARAMS_CSV_HQ,
    ECM_PARAMS_CSV_ORIG,
)

from train_models import (
    EXPERIMENTS,
    build_models,
    run_experiment,
    evaluate_on_test,
    plot_experiment_comparison,
    plot_best_experiment,
    save_feature_importance,
    train_and_evaluate,
)


def main():
    return train_and_evaluate()


if __name__ == "__main__":
    main()
