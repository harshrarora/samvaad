"""Unit tests for traditional ML baselines (src/ml/) and evaluation helpers (src/eval/)."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy import sparse

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval import (
    compute_roc_auc_safe,
    evaluate_predictions,
    paired_error_summary,
    plot_class_distribution,
    plot_confusion_matrix,
    plot_curves_comparison,
    plot_model_comparison,
    plot_overfitting_curve,
    plot_timing_comparison,
)
from src.ml import (
    build_default_models,
    make_cv_splitter,
    run_all_baselines,
    train_and_tune_model,
)


def _make_sparse_toy(n_classes: int = 7, n_per_class: int = 10, seed: int = 7):
    rng = np.random.default_rng(seed)
    n_features = n_classes * 4
    rows = []
    labels = []
    groups = []
    for c in range(n_classes):
        for i in range(n_per_class):
            vec = rng.poisson(0.15, size=n_features).astype(np.float64)
            vec[c * 4 : (c + 1) * 4] += rng.integers(2, 6, size=4)
            rows.append(vec)
            labels.append(c)
            # 2 samples per group across classes so groups span train/CV cleanly
            groups.append(f"g_{c}_{i // 2}")
    X = sparse.csr_matrix(np.vstack(rows))
    return X, np.array(labels), np.array(groups)


def _make_signed_dense_toy(n_classes: int = 8, n_per_class: int = 10, seed: int = 11):
    rng = np.random.default_rng(seed)
    n_features = 10
    centers = rng.normal(0.0, 3.0, size=(n_classes, n_features))
    y = np.repeat(np.arange(n_classes), n_per_class)
    X = centers[y] + rng.normal(0.0, 0.5, size=(len(y), n_features))
    groups = np.array([f"grp_{i // 2}" for i in range(len(y))])
    return X, y, groups


def test_grouped_cv_has_zero_group_leakage():
    X, y, groups = _make_sparse_toy(n_classes=7, n_per_class=10)
    splitter = make_cv_splitter(y, groups=groups, n_splits=4, seed=42)
    for tr_idx, va_idx in splitter.split(X, y, groups):
        assert set(groups[tr_idx]).isdisjoint(set(groups[va_idx]))


def test_run_all_baselines_sparse_non_negative_7_classes():
    X, y, groups = _make_sparse_toy(n_classes=7, n_per_class=12, seed=21)
    idx = np.random.default_rng(21).permutation(len(y))
    tr_idx, ev_idx = idx[:60], idx[60:]

    results = run_all_baselines(
        X[tr_idx],
        y[tr_idx],
        X[ev_idx],
        y[ev_idx],
        groups_train=groups[tr_idx],
        feature_mode="non_negative",
        cv_splits=3,
        seed=42,
    )
    names = [r["name"] for r in results]
    assert names == ["KNN", "DecisionTree", "RandomForest", "MultinomialNB"]
    for r in results:
        assert r["train_time_sec"] >= 0.0
        assert r["inference_time_sec"] >= 0.0
        assert r["y_pred"].shape == (len(ev_idx),)
        assert r["y_proba"].shape == (len(ev_idx), 7)
        assert r["eval_accuracy"] > 0.5


def test_run_all_baselines_continuous_signed_8_classes_with_optional():
    X, y, groups = _make_signed_dense_toy(n_classes=8, n_per_class=12, seed=33)
    idx = np.random.default_rng(33).permutation(len(y))
    tr_idx, ev_idx = idx[:72], idx[72:]

    results = run_all_baselines(
        X[tr_idx],
        y[tr_idx],
        X[ev_idx],
        y[ev_idx],
        groups_train=groups[tr_idx],
        feature_mode="continuous",
        cv_splits=3,
        seed=42,
        include_optional=True,
    )
    names = [r["name"] for r in results]
    assert names == [
        "KNN",
        "DecisionTree",
        "RandomForest",
        "GaussianNB",
        "LogisticRegression",
        "LinearSVC",
    ]
    for r in results:
        assert r["y_proba"].shape == (len(ev_idx), 8)
        assert r["eval_accuracy"] > 0.5


def test_multinomial_nb_rejects_negative_features():
    X, y, _ = _make_signed_dense_toy(n_classes=7, n_per_class=6, seed=5)
    assert np.min(X) < 0.0
    specs = build_default_models(feature_mode="non_negative")
    est, grid = specs["MultinomialNB"]
    with pytest.raises(ValueError, match="non-negative"):
        train_and_tune_model("MultinomialNB", est, grid, X, y, feature_mode="non_negative", cv_splits=2)


def test_metrics_match_classification_vi_cat_fish_hen_example():
    # Exact counts from Classification-VI slides 15-17 (Predicted=rows, Actual=cols)
    # Cat=0, Fish=1, Hen=2
    counts = np.array(
        [
            [4, 6, 3],
            [1, 2, 0],
            [1, 2, 6],
        ]
    )
    y_true = []
    y_pred = []
    for pred in range(3):
        for actual in range(3):
            y_pred.extend([pred] * counts[pred, actual])
            y_true.extend([actual] * counts[pred, actual])

    res = evaluate_predictions(y_true, y_pred, class_names=["Cat", "Fish", "Hen"])
    assert np.isclose(res["accuracy"], 12 / 25)
    assert np.isclose(res["misclassification_rate"], 13 / 25)
    expected_macro_p = (4 / 13 + 2 / 3 + 6 / 9) / 3
    expected_macro_r = (4 / 6 + 2 / 10 + 6 / 9) / 3
    assert np.isclose(res["macro_precision"], expected_macro_p, atol=1e-6)
    assert np.isclose(res["macro_recall"], expected_macro_r, atol=1e-6)
    assert res["confusion_matrix"].shape == (3, 3)


def test_roc_auc_safe_handles_missing_class_and_none():
    y_true = np.array([0, 0, 1, 1])
    probs = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.7, 0.2, 0.1],
            [0.1, 0.8, 0.1],
            [0.2, 0.7, 0.1],
        ]
    )
    auc = compute_roc_auc_safe(y_true, probs, labels=[0, 1, 2])
    assert auc is not None and np.isclose(auc, 1.0)
    assert compute_roc_auc_safe(np.array([0, 0, 0]), probs[:3]) is None
    assert compute_roc_auc_safe(y_true, None) is None


def test_paired_error_summary_exact_counts():
    y_true = np.array([0, 1, 2, 0])
    base = np.array([0, 0, 2, 1])   # right, wrong, right, wrong
    cand = np.array([0, 1, 0, 1])   # right, right, wrong, wrong
    s = paired_error_summary(y_true, base, cand)
    assert s == {
        "both_correct": 1,
        "both_wrong": 1,
        "fixed": 1,
        "introduced": 1,
        "total": 4,
    }


def test_all_plot_helpers_save_png(tmp_path: Path):
    cm = np.array([[5, 1], [2, 4]])
    paths = [
        tmp_path / "cm.png",
        tmp_path / "dist.png",
        tmp_path / "curves.png",
        tmp_path / "overfit.png",
        tmp_path / "compare.png",
        tmp_path / "timing.png",
    ]
    figs = [
        plot_confusion_matrix(cm, class_names=["A", "B"], save_path=paths[0]),
        plot_class_distribution({"A": 6, "B": 6}, save_path=paths[1]),
        plot_curves_comparison(
            {
                "adam": {"epoch": [1, 2], "train_data_loss": [1.0, 0.5]},
                "momentum": {"epoch": [1, 2], "train_data_loss": [1.1, 0.7]},
            },
            save_path=paths[2],
        ),
        plot_overfitting_curve(
            {"epoch": [1, 2], "train_data_loss": [1.0, 0.4], "val_loss": [1.0, 0.6]},
            save_path=paths[3],
        ),
        plot_model_comparison({"KNN": 0.72, "DNN": 0.85}, save_path=paths[4]),
        plot_timing_comparison({"KNN": 0.1, "DNN": 1.2}, {"KNN": 0.05, "DNN": 0.01}, save_path=paths[5]),
    ]
    for fig, p in zip(figs, paths):
        plt.close(fig)
        assert p.exists() and p.stat().st_size > 1000
