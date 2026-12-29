"""Classification evaluation metrics matching UCS551 Classification-VI."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_roc_auc_safe(
    y_true: np.ndarray,
    y_proba: np.ndarray | None,
    labels: list[int] | None = None,
) -> float | None:
    """Compute binary or multiclass OvR macro ROC-AUC, returning None if undefined."""
    if y_proba is None:
        return None
    yt = np.asarray(y_true)
    probs = np.asarray(y_proba)
    unique_true = np.unique(yt)
    if unique_true.size < 2:
        return None

    try:
        if probs.ndim == 1 or probs.shape[1] == 1:
            return float(roc_auc_score(yt, probs.ravel()))
        if probs.shape[1] == 2:
            return float(roc_auc_score(yt, probs[:, 1]))
        all_labels = labels if labels is not None else list(range(probs.shape[1]))
        if unique_true.size < len(all_labels):
            # Restrict to classes present in y_true to avoid sklearn errors
            present = sorted(int(c) for c in unique_true)
            sub_probs = probs[:, present]
            row_sums = np.sum(sub_probs, axis=1, keepdims=True)
            row_sums = np.where(row_sums == 0.0, 1.0, row_sums)
            sub_probs = sub_probs / row_sums
            if len(present) == 2:
                y_bin = (yt == present[1]).astype(np.int64)
                return float(roc_auc_score(y_bin, sub_probs[:, 1]))
            return float(
                roc_auc_score(yt, sub_probs, multi_class="ovr", average="macro", labels=present)
            )
        return float(
            roc_auc_score(yt, probs, multi_class="ovr", average="macro", labels=all_labels)
        )
    except ValueError:
        return None


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    class_names: list[str] | None = None,
    train_time_sec: float | None = None,
    inference_time_sec: float | None = None,
) -> dict[str, Any]:
    """Compute standard classification metrics and confusion matrix."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if yt.shape[0] != yp.shape[0]:
        raise ValueError("y_true and y_pred must have the same number of samples.")

    if class_names is not None:
        labels = list(range(len(class_names)))
    else:
        labels = sorted(int(c) for c in np.unique(np.concatenate([yt, yp])))

    acc = float(accuracy_score(yt, yp))
    cm = confusion_matrix(yt, yp, labels=labels)
    report = classification_report(
        yt,
        yp,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy": acc,
        "misclassification_rate": float(1.0 - acc),
        "macro_precision": float(precision_score(yt, yp, average="macro", zero_division=0)),
        "weighted_precision": float(precision_score(yt, yp, average="weighted", zero_division=0)),
        "macro_recall": float(recall_score(yt, yp, average="macro", zero_division=0)),
        "weighted_recall": float(recall_score(yt, yp, average="weighted", zero_division=0)),
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(yt, yp, average="weighted", zero_division=0)),
        "roc_auc_ovr_macro": compute_roc_auc_safe(yt, y_proba, labels=labels),
        "confusion_matrix": cm,
        "labels": labels,
        "class_names": class_names,
        "classification_report": report,
        "train_time_sec": train_time_sec,
        "inference_time_sec": inference_time_sec,
    }


def paired_error_summary(
    y_true: np.ndarray,
    preds_baseline: np.ndarray,
    preds_candidate: np.ndarray,
) -> dict[str, int]:
    """Count agreed/changed errors between a baseline model and a candidate model."""
    yt = np.asarray(y_true)
    base_ok = np.asarray(preds_baseline) == yt
    cand_ok = np.asarray(preds_candidate) == yt
    return {
        "both_correct": int(np.sum(base_ok & cand_ok)),
        "both_wrong": int(np.sum(~base_ok & ~cand_ok)),
        "fixed": int(np.sum(~base_ok & cand_ok)),
        "introduced": int(np.sum(base_ok & ~cand_ok)),
        "total": int(yt.shape[0]),
    }
