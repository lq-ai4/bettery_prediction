from pipeline import *
sys.path.insert(0,str(src))
from eis_model_optimization_stage4A import *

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

