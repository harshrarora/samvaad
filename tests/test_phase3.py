"""Unit tests and gradchecks for Phase 3: MultiTaskDNN, routing, and confidence policy."""

from __future__ import annotations

import ast
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse
from sklearn.linear_model import LogisticRegression

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ml import (
    GroupedExpertRouter,
    apply_confidence_policy,
    compare_direct_hard_oracle,
    compute_calibration_ece,
    compute_oof_language_probs,
    fuse_text_and_lang_probs,
    group_language_probabilities,
    map_labels_to_groups,
    select_review_thresholds,
    shannon_entropy,
    uncertainty_signals,
)
from src.nn import MultiTaskDNN, one_hot_encode


def _multitask_gradcheck(
    model: MultiTaskDNN,
    A0: np.ndarray,
    Y_lang: np.ndarray,
    Y_dept: np.ndarray,
    eps: float = 1e-6,
    dropout_masks: dict[str, np.ndarray] | None = None,
) -> float:
    is_train = dropout_masks is not None
    _, _, cache = model.forward_propagation(A0, training=is_train, dropout_masks=dropout_masks)
    grads = model.backward_propagation(cache, Y_lang, Y_dept)

    max_rel = 0.0
    for l in range(1, model._total_slots + 1):
        for p_key, g_key in ((f"W{l}", f"dW{l}"), (f"b{l}", f"db{l}")):
            param = model.parameters[p_key]
            g_num = np.zeros_like(param)
            it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
            while not it.finished:
                idx = it.multi_index
                orig = float(param[idx])

                param[idx] = orig + eps
                _, _, cp = model.forward_propagation(A0, training=is_train, dropout_masks=dropout_masks)
                lp, _, _ = model.compute_loss(
                    cp["Z_lang"], Y_lang, cp["Z_dept"], Y_dept, include_regularization=True
                )

                param[idx] = orig - eps
                _, _, cm = model.forward_propagation(A0, training=is_train, dropout_masks=dropout_masks)
                lm, _, _ = model.compute_loss(
                    cm["Z_lang"], Y_lang, cm["Z_dept"], Y_dept, include_regularization=True
                )

                param[idx] = orig
                g_num[idx] = (lp - lm) / (2.0 * eps)
                it.iternext()

            g_ana = grads[g_key]
            denom = np.linalg.norm(g_ana) + np.linalg.norm(g_num)
            if denom > 0:
                max_rel = max(max_rel, float(np.linalg.norm(g_ana - g_num) / denom))
    return max_rel


def test_multitask_pure_numpy_imports_only():
    forbidden = {"torch", "tensorflow", "keras", "jax", "autograd", "sklearn", "scipy"}
    path = REPO_ROOT / "src" / "nn" / "multitask.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden


@pytest.mark.parametrize("hidden_act", ["sigmoid", "tanh", "relu", "leaky_relu"])
def test_multitask_gradcheck_all_activations(hidden_act: str):
    rng = np.random.default_rng(101)
    model = MultiTaskDNN(
        shared_dims=[4, 5, 4],
        n_lang=7,
        n_dept=8,
        hidden_activation=hidden_act,
        initialization="xavier",
        task_lambda=0.35,
        seed=101,
        dtype=np.float64,
    )
    A0 = rng.normal(0.15, 0.7, size=(4, 6))
    Yl = one_hot_encode(rng.integers(0, 7, size=6), 7, dtype=np.float64)
    Yd = one_hot_encode(rng.integers(0, 8, size=6), 8, dtype=np.float64)
    rel_err = _multitask_gradcheck(model, A0, Yl, Yd, eps=1e-6)
    assert rel_err < 1e-7, f"MultiTask gradcheck failed ({hidden_act}): {rel_err}"


def test_multitask_gradcheck_with_l1_l2_dropout():
    rng = np.random.default_rng(202)
    model = MultiTaskDNN(
        shared_dims=[4, 6, 5],
        n_lang=7,
        n_dept=8,
        hidden_activation="tanh",
        initialization="he",
        task_lambda=0.4,
        l1_lambda=0.05,
        l2_lambda=0.1,
        dropout_rate=0.25,
        seed=202,
        dtype=np.float64,
    )
    for l in range(1, model._total_slots + 1):
        W = model.parameters[f"W{l}"]
        W[np.abs(W) < 0.05] += 0.15

    A0 = rng.normal(0.2, 0.6, size=(4, 5))
    Yl = one_hot_encode(rng.integers(0, 7, size=5), 7, dtype=np.float64)
    Yd = one_hot_encode(rng.integers(0, 8, size=5), 8, dtype=np.float64)
    kp = 1.0 - model.dropout_rate
    masks = {
        "D1": (rng.random((6, 5)) < kp).astype(np.float64) / kp,
        "D2": (rng.random((5, 5)) < kp).astype(np.float64) / kp,
    }
    rel_err = _multitask_gradcheck(model, A0, Yl, Yd, eps=1e-6, dropout_masks=masks)
    assert rel_err < 1e-7, f"MultiTask L1+L2+dropout gradcheck failed: {rel_err}"


def test_multitask_trains_and_saves_reloads(tmp_path: Path):
    rng = np.random.default_rng(7)
    n = 112
    y_lang = np.arange(n) % 7
    y_dept = (np.arange(n) * 3) % 8
    c_lang = rng.normal(0.0, 2.0, size=(7, 6))
    c_dept = rng.normal(0.0, 2.0, size=(8, 6))
    X = np.hstack([c_lang[y_lang], c_dept[y_dept]]) + rng.normal(0.0, 0.4, size=(n, 12))

    model = MultiTaskDNN(
        shared_dims=[12, 24, 16],
        n_lang=7,
        n_dept=8,
        task_lambda=0.4,
        optimizer="adam",
        learning_rate=0.03,
        seed=7,
        dtype=np.float32,
    )
    hist = model.fit(
        X[:84],
        y_lang[:84],
        y_dept[:84],
        X_val=X[84:],
        y_lang_val=y_lang[84:],
        y_dept_val=y_dept[84:],
        epochs=25,
        batch_size=16,
        early_stopping=True,
        patience=8,
    )
    assert hist["train_loss"][-1] < hist["train_loss"][0]
    assert model.parameters["W1"].dtype == np.float32

    prefix = tmp_path / "mt_ckpt"
    model.save(prefix)
    reloaded = MultiTaskDNN.load(prefix)
    pl1, pd1 = model.predict_proba(X[84:])
    pl2, pd2 = reloaded.predict_proba(X[84:])
    assert np.array_equal(pl1, pl2)
    assert np.array_equal(pd1, pd2)


def test_oof_fusion_and_language_grouping():
    rng = np.random.default_rng(13)
    X_dense = rng.normal(size=(20, 5))
    P_lang = np.full((20, 7), 1.0 / 7.0)
    fused_d = fuse_text_and_lang_probs(X_dense, P_lang)
    assert fused_d.shape == (20, 12)

    X_sp = sparse.csr_matrix(np.abs(X_dense))
    fused_s = fuse_text_and_lang_probs(X_sp, P_lang)
    assert sparse.issparse(fused_s) and fused_s.shape == (20, 12)

    lang_names = [
        "English",
        "Hindi",
        "Romanized Hindi",
        "Hinglish",
        "Punjabi",
        "Romanized Punjabi",
        "Punjabi-English",
    ]
    grouped, gnames = group_language_probabilities(P_lang, lang_names)
    assert gnames == ["english", "indic", "mixed"]
    assert grouped.shape == (20, 3)
    assert np.allclose(np.sum(grouped, axis=1), 1.0)
    # 1 English, 4 Indic (hi, pa, rom_hi, rom_pa), 2 Mixed (hinglish, punjabi-english)
    assert np.allclose(grouped[0], [1 / 7, 4 / 7, 2 / 7])

    mapped = map_labels_to_groups(lang_names)
    assert list(mapped) == ["english", "indic", "indic", "mixed", "indic", "indic", "mixed"]


def test_oof_language_probs_and_grouped_router_with_fallback():
    rng = np.random.default_rng(42)
    n = 70
    y_lang = np.arange(n) % 7
    y_dept = np.arange(n) % 8
    groups = np.array([f"w_{i // 2}" for i in range(n)])
    X = rng.normal(size=(n, 10))
    X[np.arange(n), y_lang] += 2.5

    oof = compute_oof_language_probs(
        LogisticRegression(max_iter=500),
        X,
        y_lang,
        groups_train=groups,
        n_classes=7,
        cv_splits=4,
    )
    assert oof.shape == (n, 7)
    assert np.allclose(np.sum(oof, axis=1), 1.0)

    # Deliberately omit department 7 from "english" expert to test global fallback
    y_group = np.array(["english" if i < 14 else ("indic" if i < 45 else "mixed") for i in range(n)])
    y_dept[(y_group == "english") & (y_dept == 7)] = 0

    router = GroupedExpertRouter(LogisticRegression(max_iter=500), n_dept=8)
    router.fit(X, y_dept, y_group)
    assert 7 not in router.expert_coverage["english"]

    p_hard = router.predict_proba_hard(X, y_group)
    assert p_hard.shape == (n, 8)
    assert np.allclose(np.sum(p_hard, axis=1), 1.0)

    p_gate = np.array([[0.2, 0.5, 0.3]] * n)
    p_soft = router.predict_proba_soft(X, p_gate)
    assert p_soft.shape == (n, 8)
    assert np.allclose(np.sum(p_soft, axis=1), 1.0)

    summary = compare_direct_hard_oracle(
        y_dept,
        np.argmax(p_soft, axis=1),
        np.argmax(p_hard, axis=1),
        y_dept,
    )
    assert summary["oracle_routing"]["accuracy"] == 1.0


def test_confidence_entropy_ece_thresholds_and_clarification():
    onehot = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    uniform = np.full((1, 8), 1.0 / 8.0)
    assert np.isclose(shannon_entropy(onehot)[0], 0.0)
    assert np.isclose(shannon_entropy(uniform)[0], math.log2(8))

    probs = np.array(
        [
            [0.92, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01],  # confident correct
            [0.36, 0.32, 0.20, 0.04, 0.02, 0.02, 0.02, 0.02],  # ambiguous portal example
            [0.85, 0.05, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01],  # confident correct
            [0.40, 0.35, 0.10, 0.05, 0.03, 0.03, 0.02, 0.02],  # ambiguous wrong
        ]
    )
    y_true = np.array([0, 1, 0, 2])
    sigs = uncertainty_signals(probs, alt_preds=np.array([0, 1, 3, 2]))
    assert np.allclose(sigs["margin"], [0.90, 0.04, 0.80, 0.05])
    # argmax(probs) = [0, 0, 0, 0], alt_preds = [0, 1, 3, 2]
    assert list(sigs["disagreement"]) == [0, 1, 1, 1]

    cal = compute_calibration_ece(y_true, probs, n_bins=5)
    assert 0.0 <= cal["ece"] <= 1.0 and len(cal["bins"]) > 0

    th = select_review_thresholds(y_true, probs, target_accepted_acc=1.0)
    assert th["accepted_accuracy"] == 1.0 and th["coverage"] >= 0.5

    depts = [
        "IT Services",
        "Placement",
        "Academics",
        "Finance",
        "Examination",
        "Hostel",
        "Mess",
        "Library",
    ]
    decisions = apply_confidence_policy(
        probs,
        depts,
        min_prob=0.5,
        min_margin=0.15,
        max_entropy=2.0,
        alt_preds=np.array([0, 1, 0, 2]),
    )
    assert decisions[0]["action"] == "auto_route"
    assert decisions[1]["action"] == "clarify"
    assert "portal" in decisions[1]["prompt"].lower()
    assert decisions[1]["alternatives"] == ["IT Services", "Placement"]
