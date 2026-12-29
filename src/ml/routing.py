"""Language-aware routing and fusion helpers (SAMVAAD Blueprint Variants 1-5 & Oracle).

Provides small, clean utilities for combining Stage-1 language probabilities
with Stage-2 department classifiers without leaking training rows.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy import sparse
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score

from .baselines import make_cv_splitter

# Default 3-expert grouping covering all 7 SAMVAAD languages.
# Configurable so space-separated or underscore-separated labels both work.
DEFAULT_LANGUAGE_GROUPS: dict[str, list[str]] = {
    "english": ["English"],
    "indic": ["Hindi", "Punjabi", "Romanized_Hindi", "Romanized_Punjabi"],
    "mixed": ["Hinglish", "Punjabi_English"],
}


def fuse_text_and_lang_probs(X_text: Any, P_lang: np.ndarray) -> Any:
    """Concatenate [X_text || P_lang] safely for sparse or dense inputs (Variant 3)."""
    p_arr = np.asarray(P_lang, dtype=np.float64)
    if X_text.shape[0] != p_arr.shape[0]:
        raise ValueError("X_text and P_lang must have the same number of rows.")
    if sparse.issparse(X_text):
        return sparse.hstack([X_text, sparse.csr_matrix(p_arr)], format="csr")
    return np.hstack([np.asarray(X_text), p_arr])


def compute_oof_language_probs(
    estimator: Any,
    X_train: Any,
    y_lang_train: np.ndarray,
    groups_train: np.ndarray | None = None,
    n_classes: int = 7,
    cv_splits: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Generate leak-free out-of-fold language probabilities on training rows."""
    y_arr = np.asarray(y_lang_train)
    cv = make_cv_splitter(y_arr, groups=groups_train, n_splits=cv_splits, seed=seed)
    oof = np.zeros((X_train.shape[0], n_classes), dtype=np.float64)

    split_iter = cv.split(X_train, y_arr, groups_train) if groups_train is not None else cv.split(X_train, y_arr)
    for tr_idx, va_idx in split_iter:
        model = clone(estimator)
        model.fit(X_train[tr_idx], y_arr[tr_idx])
        probs = model.predict_proba(X_train[va_idx])
        for col_i, cls_label in enumerate(model.classes_):
            oof[va_idx, int(cls_label)] = probs[:, col_i]

    return oof


def _normalize_label(label: str) -> str:
    return label.strip().lower().replace("-", "_").replace(" ", "_")


def group_language_probabilities(
    P_lang: np.ndarray,
    lang_names: list[str],
    group_map: dict[str, list[str]] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Sum 7-class language probabilities into expert-group weights."""
    gmap = DEFAULT_LANGUAGE_GROUPS if group_map is None else group_map
    group_names = list(gmap.keys())
    norm_to_idx = {_normalize_label(name): i for i, name in enumerate(lang_names)}

    grouped = np.zeros((P_lang.shape[0], len(group_names)), dtype=np.float64)
    for g_i, g_name in enumerate(group_names):
        col_indices = []
        for lang in gmap[g_name]:
            key = _normalize_label(lang)
            if key in norm_to_idx:
                col_indices.append(norm_to_idx[key])
        if col_indices:
            grouped[:, g_i] = np.sum(P_lang[:, col_indices], axis=1)

    return grouped, group_names


def map_labels_to_groups(
    y_lang_labels: list[str] | np.ndarray,
    group_map: dict[str, list[str]] | None = None,
) -> np.ndarray:
    """Map string language labels to their configured expert group name."""
    gmap = DEFAULT_LANGUAGE_GROUPS if group_map is None else group_map
    lang_to_group: dict[str, str] = {}
    for g_name, langs in gmap.items():
        for lang in langs:
            lang_to_group[_normalize_label(lang)] = g_name

    out = []
    for lbl in y_lang_labels:
        key = _normalize_label(str(lbl))
        if key not in lang_to_group:
            raise ValueError(f"Language label '{lbl}' is not mapped in group_map.")
        out.append(lang_to_group[key])
    return np.array(out)


def _align_proba(model: Any, X: Any, n_classes: int) -> np.ndarray:
    probs = model.predict_proba(X)
    aligned = np.zeros((X.shape[0], n_classes), dtype=np.float64)
    for col_i, cls_label in enumerate(model.classes_):
        aligned[:, int(cls_label)] = probs[:, col_i]
    return aligned


class GroupedExpertRouter:
    """Language-group specialist router with global fallback (Variants 4 & 5).

    Trains one global department model plus one specialist per language group.
    If an expert does not see all departments in training, missing class columns
    fall back to the global model probabilities cleanly.
    """

    def __init__(
        self,
        base_estimator: Any,
        n_dept: int = 8,
        lang_names: list[str] | None = None,
        group_map: dict[str, list[str]] | None = None,
    ) -> None:
        self.base_estimator = base_estimator
        self.n_dept = int(n_dept)
        self.group_map = DEFAULT_LANGUAGE_GROUPS if group_map is None else group_map
        self.group_names = list(self.group_map.keys())
        self.lang_names = lang_names

        self.global_model: Any | None = None
        self.experts: dict[str, Any | None] = {}
        self.expert_coverage: dict[str, list[int]] = {}

    def fit(
        self,
        X_train: Any,
        y_dept_train: np.ndarray,
        y_lang_group_train: np.ndarray,
    ) -> "GroupedExpertRouter":
        y_d = np.asarray(y_dept_train)
        y_g = np.asarray(y_lang_group_train)

        self.global_model = clone(self.base_estimator)
        self.global_model.fit(X_train, y_d)

        for g_name in self.group_names:
            mask = y_g == g_name
            present_classes = sorted(int(c) for c in np.unique(y_d[mask])) if np.any(mask) else []
            self.expert_coverage[g_name] = present_classes
            if len(present_classes) >= 2:
                expert = clone(self.base_estimator)
                expert.fit(X_train[mask], y_d[mask])
                self.experts[g_name] = expert
            else:
                self.experts[g_name] = None

        return self

    def _expert_probs(self, g_name: str, X: Any, global_probs: np.ndarray) -> np.ndarray:
        expert = self.experts.get(g_name)
        if expert is None:
            return global_probs.copy()
        present = self.expert_coverage[g_name]
        if len(present) == self.n_dept:
            return _align_proba(expert, X, self.n_dept)

        # Blend specialist outputs only for classes seen by that expert,
        # filling missing departments from global fallback and renormalizing.
        raw_exp = _align_proba(expert, X, self.n_dept)
        missing = [c for c in range(self.n_dept) if c not in present]
        combined = raw_exp.copy()
        for c in missing:
            combined[:, c] = global_probs[:, c]
        row_sums = np.sum(combined, axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0.0, 1.0, row_sums)
        return combined / row_sums

    def predict_proba_hard(self, X: Any, pred_group: np.ndarray) -> np.ndarray:
        """Variant 4: Route each sample to its top predicted language-group expert."""
        if self.global_model is None:
            raise RuntimeError("Router must be fit before calling predict_proba_hard.")
        global_probs = _align_proba(self.global_model, X, self.n_dept)
        out = global_probs.copy()
        groups = np.asarray(pred_group)
        for g_name in self.group_names:
            mask = groups == g_name
            if np.any(mask):
                out[mask] = self._expert_probs(g_name, X[mask], global_probs[mask])
        return out

    def predict_proba_soft(self, X: Any, P_group: np.ndarray) -> np.ndarray:
        """Variant 5: Soft Mixture of Experts P(D|x) = sum_l P(D|x,l) * P(l|x)."""
        if self.global_model is None:
            raise RuntimeError("Router must be fit before calling predict_proba_soft.")
        gates = np.asarray(P_group, dtype=np.float64)
        if gates.shape != (X.shape[0], len(self.group_names)):
            raise ValueError(
                f"Expected P_group shape {(X.shape[0], len(self.group_names))}, got {gates.shape}."
            )
        global_probs = _align_proba(self.global_model, X, self.n_dept)
        out = np.zeros((X.shape[0], self.n_dept), dtype=np.float64)
        for g_i, g_name in enumerate(self.group_names):
            exp_probs = self._expert_probs(g_name, X, global_probs)
            out += gates[:, g_i : g_i + 1] * exp_probs

        # Fallback to global probabilities if a row's gate weights sum to 0
        zero_mask = np.sum(gates, axis=1) == 0.0
        if np.any(zero_mask):
            out[zero_mask] = global_probs[zero_mask]
        return out


def compare_direct_hard_oracle(
    y_true: np.ndarray,
    preds_direct: np.ndarray,
    preds_hard: np.ndarray,
    preds_oracle: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Summarize Direct vs Hard Routing vs Oracle Routing (Blueprint p. 11)."""
    yt = np.asarray(y_true)
    summary = {}
    for label, preds in (
        ("direct", preds_direct),
        ("hard_routing", preds_hard),
        ("oracle_routing", preds_oracle),
    ):
        summary[label] = {
            "accuracy": float(accuracy_score(yt, preds)),
            "macro_f1": float(f1_score(yt, preds, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(yt, preds, average="weighted", zero_division=0)),
        }
    return summary
