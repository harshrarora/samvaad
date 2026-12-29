"""Traditional ML baselines, routing variants, and confidence policy for SAMVAAD."""

from .baselines import (
    build_default_models,
    make_cv_splitter,
    predict_with_timing,
    run_all_baselines,
    train_and_tune_model,
)
from .confidence import (
    apply_confidence_policy,
    compute_calibration_ece,
    select_review_thresholds,
    shannon_entropy,
    uncertainty_signals,
)
from .routing import (
    DEFAULT_LANGUAGE_GROUPS,
    GroupedExpertRouter,
    compare_direct_hard_oracle,
    compute_oof_language_probs,
    fuse_text_and_lang_probs,
    group_language_probabilities,
    map_labels_to_groups,
)

__all__ = [
    "DEFAULT_LANGUAGE_GROUPS",
    "GroupedExpertRouter",
    "apply_confidence_policy",
    "build_default_models",
    "compare_direct_hard_oracle",
    "compute_calibration_ece",
    "compute_oof_language_probs",
    "fuse_text_and_lang_probs",
    "group_language_probabilities",
    "make_cv_splitter",
    "map_labels_to_groups",
    "predict_with_timing",
    "run_all_baselines",
    "select_review_thresholds",
    "shannon_entropy",
    "train_and_tune_model",
    "uncertainty_signals",
]
