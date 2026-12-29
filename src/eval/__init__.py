"""Evaluation metrics and plotting helpers for SAMVAAD (UCS551 Task 9)."""

from .metrics import compute_roc_auc_safe, evaluate_predictions, paired_error_summary
from .plots import (
    plot_class_distribution,
    plot_confusion_matrix,
    plot_curves_comparison,
    plot_model_comparison,
    plot_overfitting_curve,
    plot_timing_comparison,
)

__all__ = [
    "compute_roc_auc_safe",
    "evaluate_predictions",
    "paired_error_summary",
    "plot_class_distribution",
    "plot_confusion_matrix",
    "plot_curves_comparison",
    "plot_model_comparison",
    "plot_overfitting_curve",
    "plot_timing_comparison",
]
