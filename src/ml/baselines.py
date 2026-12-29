"""Traditional ML baseline classifiers and leakage-safe CV tuning (UCS551 Task 4).

Implements the 4 mandatory classifiers using scikit-learn (only Tasks 5-8 require
pure-NumPy scratch code):
  - KNN (cosine distance for sparse text vectors, euclidean/manhattan for dense)
  - Decision Tree (gini / entropy)
  - Random Forest (bagging with random feature subsets and optional OOB score)
  - Naive Bayes (MultinomialNB for non-negative counts/TF-IDF, GaussianNB for
    dense signed SVD/PCA features)

Optional linear controls (LogisticRegression, LinearSVC) are also provided in a
separate helper so experiments can include them if needed.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    StratifiedGroupKFold,
    StratifiedKFold,
)
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


def _is_sparse(X: Any) -> bool:
    return hasattr(X, "toarray") and hasattr(X, "data")


def _min_value(X: Any) -> float:
    if _is_sparse(X):
        return float(X.data.min()) if X.data.size > 0 else 0.0
    arr = np.asarray(X)
    return float(np.min(arr)) if arr.size > 0 else 0.0


def _ensure_non_negative(X: Any, model_name: str) -> None:
    min_val = _min_value(X)
    if min_val < 0.0:
        raise ValueError(
            f"{model_name} requires non-negative features (found min={min_val:.4f}). "
            "Use feature_mode='continuous' (GaussianNB) for signed SVD/PCA inputs."
        )


def make_cv_splitter(
    y: np.ndarray,
    groups: np.ndarray | None = None,
    n_splits: int = 5,
    seed: int = 42,
):
    """Create a leakage-safe CV splitter using only training labels/groups."""
    y_arr = np.asarray(y)
    _, class_counts = np.unique(y_arr, return_counts=True)
    max_class_splits = int(class_counts.min())

    if groups is not None:
        g_arr = np.asarray(groups)
        n_groups = int(len(np.unique(g_arr)))
        k = min(n_splits, n_groups)
        if k < 2:
            raise ValueError("Need at least 2 distinct groups for grouped cross-validation.")
        # Prefer StratifiedGroupKFold when every class has enough samples
        if max_class_splits >= k:
            return StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        return GroupKFold(n_splits=k)

    k = min(n_splits, max_class_splits)
    if k < 2:
        raise ValueError("Need at least 2 samples per class for stratified cross-validation.")
    return StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)


def build_default_models(
    feature_mode: str = "non_negative",
    seed: int = 42,
    include_optional: bool = False,
) -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    """Return the 4 mandatory ML baselines and small, sensible tuning grids.

    Args:
        feature_mode: "non_negative" for BoW/TF-IDF (uses MultinomialNB + cosine KNN)
            or "continuous" for dense signed SVD/PCA (uses GaussianNB + euclidean KNN).
        seed: Random seed for reproducible trees and forests.
        include_optional: Add LogisticRegression and calibrated LinearSVC controls.
    """
    if feature_mode not in ("non_negative", "continuous"):
        raise ValueError("feature_mode must be 'non_negative' or 'continuous'.")

    if feature_mode == "non_negative":
        knn_grid: dict[str, list[Any]] = {
            "n_neighbors": [3, 5, 7, 9],
            "metric": ["cosine"],
            "weights": ["uniform", "distance"],
        }
        nb_model: Any = MultinomialNB()
        # Classification-IV slide 13: Laplace (alpha=1) or Lidstone (0 < alpha < 1)
        nb_grid: dict[str, list[Any]] = {"alpha": [0.1, 0.25, 0.5, 1.0]}
        nb_name = "MultinomialNB"
    else:
        knn_grid = {
            "n_neighbors": [3, 5, 7, 9],
            "metric": ["euclidean", "manhattan"],
            "weights": ["uniform", "distance"],
        }
        nb_model = GaussianNB()
        nb_grid = {"var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6]}
        nb_name = "GaussianNB"

    models: dict[str, tuple[Any, dict[str, list[Any]]]] = {
        "KNN": (KNeighborsClassifier(), knn_grid),
        "DecisionTree": (
            DecisionTreeClassifier(random_state=seed),
            {
                "criterion": ["gini", "entropy"],
                "max_depth": [None, 10, 20],
                "min_samples_leaf": [1, 2, 5],
            },
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=seed, n_jobs=-1),
            {
                "n_estimators": [100, 200],
                "max_features": ["sqrt", "log2"],
                "max_depth": [None, 20],
            },
        ),
        nb_name: (nb_model, nb_grid),
    }

    if include_optional:
        models["LogisticRegression"] = (
            LogisticRegression(max_iter=1000, random_state=seed),
            {"C": [0.1, 1.0, 5.0]},
        )
        models["LinearSVC"] = (
            CalibratedClassifierCV(LinearSVC(random_state=seed), cv=3),
            {"estimator__C": [0.1, 1.0, 5.0]},
        )

    return models


def _prepare_input(X: Any, model_name: str, feature_mode: str) -> Any:
    """Validate non-negativity for MultinomialNB and densify for GaussianNB."""
    if model_name == "MultinomialNB":
        _ensure_non_negative(X, model_name)
    if model_name == "GaussianNB" and _is_sparse(X):
        return X.toarray()
    return X


def train_and_tune_model(
    name: str,
    estimator: Any,
    param_grid: dict[str, list[Any]],
    X_train: Any,
    y_train: np.ndarray,
    groups_train: np.ndarray | None = None,
    feature_mode: str = "non_negative",
    cv_splits: int = 5,
    scoring: str = "f1_macro",
    seed: int = 42,
) -> dict[str, Any]:
    """Tune one model using train-only CV and record fit time and best CV score."""
    X_tr = _prepare_input(X_train, name, feature_mode)
    y_tr = np.asarray(y_train)
    cv = make_cv_splitter(y_tr, groups=groups_train, n_splits=cv_splits, seed=seed)

    # Filter KNN neighbors if a training fold could be smaller than max k
    grid = dict(param_grid)
    if name == "KNN" and "n_neighbors" in grid:
        n_train_min = int(np.floor(len(y_tr) * (cv.get_n_splits() - 1) / cv.get_n_splits()))
        valid_k = [k for k in grid["n_neighbors"] if k <= n_train_min]
        grid["n_neighbors"] = valid_k if valid_k else [max(1, n_train_min)]

    t0 = time.perf_counter()
    if grid:
        search = GridSearchCV(
            estimator=clone(estimator),
            param_grid=grid,
            cv=cv,
            scoring=scoring,
            refit=True,
            n_jobs=1,
            error_score="raise",
        )
        if groups_train is not None:
            search.fit(X_tr, y_tr, groups=np.asarray(groups_train))
        else:
            search.fit(X_tr, y_tr)
        best_model = search.best_estimator_
        best_params = dict(search.best_params_)
        best_cv_score = float(search.best_score_)
    else:
        best_model = clone(estimator)
        best_model.fit(X_tr, y_tr)
        best_params = {}
        best_cv_score = float("nan")

    train_time_sec = time.perf_counter() - t0

    return {
        "name": name,
        "model": best_model,
        "best_params": best_params,
        "best_cv_score": best_cv_score,
        "train_time_sec": float(train_time_sec),
        "feature_mode": feature_mode,
        "scoring": scoring,
    }


def predict_with_timing(
    model_name: str,
    model: Any,
    X: Any,
    feature_mode: str = "non_negative",
) -> dict[str, Any]:
    """Run prediction and probability inference while recording latency."""
    X_in = _prepare_input(X, model_name, feature_mode)
    t0 = time.perf_counter()
    y_pred = model.predict(X_in)
    y_proba = model.predict_proba(X_in) if hasattr(model, "predict_proba") else None
    inference_time_sec = time.perf_counter() - t0
    return {
        "y_pred": y_pred,
        "y_proba": y_proba,
        "inference_time_sec": float(inference_time_sec),
    }


def run_all_baselines(
    X_train: Any,
    y_train: np.ndarray,
    X_eval: Any,
    y_eval: np.ndarray,
    groups_train: np.ndarray | None = None,
    feature_mode: str = "non_negative",
    cv_splits: int = 5,
    scoring: str = "f1_macro",
    seed: int = 42,
    include_optional: bool = False,
) -> list[dict[str, Any]]:
    """Train, tune (train-only CV), and evaluate all traditional ML baselines."""
    specs = build_default_models(
        feature_mode=feature_mode,
        seed=seed,
        include_optional=include_optional,
    )
    y_ev = np.asarray(y_eval)
    results: list[dict[str, Any]] = []

    for name, (estimator, grid) in specs.items():
        fit_info = train_and_tune_model(
            name=name,
            estimator=estimator,
            param_grid=grid,
            X_train=X_train,
            y_train=y_train,
            groups_train=groups_train,
            feature_mode=feature_mode,
            cv_splits=cv_splits,
            scoring=scoring,
            seed=seed,
        )
        pred_info = predict_with_timing(
            model_name=name,
            model=fit_info["model"],
            X=X_eval,
            feature_mode=feature_mode,
        )
        results.append(
            {
                **fit_info,
                **pred_info,
                "eval_accuracy": float(accuracy_score(y_ev, pred_info["y_pred"])),
                "eval_macro_f1": float(f1_score(y_ev, pred_info["y_pred"], average="macro", zero_division=0)),
                "eval_weighted_f1": float(f1_score(y_ev, pred_info["y_pred"], average="weighted", zero_division=0)),
            }
        )

    return results
