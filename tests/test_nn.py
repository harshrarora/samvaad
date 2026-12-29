"""Unit, numerical-stability, and finite-difference gradient tests for src/nn/."""

from __future__ import annotations

import ast
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.nn import (
    NeuralNetwork,
    Optimizer,
    SUPPORTED_OPTIMIZERS,
    binary_cross_entropy_from_logits,
    categorical_cross_entropy_from_logits,
    copy_parameters,
    grid_search,
    initialize_parameters,
    log_softmax,
    one_hot_encode,
    random_search,
    sigmoid,
    softmax,
)


def _finite_diff_rel_error(
    model: NeuralNetwork,
    A0: np.ndarray,
    Y: np.ndarray,
    eps: float = 1e-6,
    dropout_masks: dict[str, np.ndarray] | None = None,
) -> float:
    """Compute maximum relative error between analytical and central-difference gradients."""
    is_train = dropout_masks is not None
    _, cache = model.forward_propagation(A0, training=is_train, dropout_masks=dropout_masks)
    grads = model.backward_propagation(cache, Y)

    max_rel = 0.0
    for l in range(1, model.num_layers + 1):
        for p_key, g_key in ((f"W{l}", f"dW{l}"), (f"b{l}", f"db{l}")):
            param = model.parameters[p_key]
            grad_num = np.zeros_like(param)
            it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
            while not it.finished:
                idx = it.multi_index
                orig = float(param[idx])

                param[idx] = orig + eps
                _, c_plus = model.forward_propagation(A0, training=is_train, dropout_masks=dropout_masks)
                loss_plus = model.compute_loss(c_plus[f"Z{model.num_layers}"], Y, include_regularization=True)

                param[idx] = orig - eps
                _, c_minus = model.forward_propagation(A0, training=is_train, dropout_masks=dropout_masks)
                loss_minus = model.compute_loss(c_minus[f"Z{model.num_layers}"], Y, include_regularization=True)

                param[idx] = orig
                grad_num[idx] = (loss_plus - loss_minus) / (2.0 * eps)
                it.iternext()

            grad_ana = grads[g_key]
            num_norm = np.linalg.norm(grad_ana - grad_num)
            den_norm = np.linalg.norm(grad_ana) + np.linalg.norm(grad_num)
            if den_norm > 0:
                rel = float(num_norm / den_norm)
                max_rel = max(max_rel, rel)
    return max_rel


def _make_toy_classification(
    n_samples: int = 80,
    n_features: int = 6,
    n_classes: int = 7,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 2.5, size=(n_classes, n_features))
    y = np.arange(n_samples) % n_classes
    X = centers[y] + rng.normal(0.0, 0.5, size=(n_samples, n_features))
    return X, y


# ---------------------------------------------------------------------------
# 1. Pure-NumPy import hygiene guard
# ---------------------------------------------------------------------------

def test_src_nn_pure_numpy_imports_only():
    forbidden = {"torch", "tensorflow", "keras", "jax", "autograd", "sklearn", "scipy"}
    nn_dir = REPO_ROOT / "src" / "nn"
    py_files = list(nn_dir.glob("*.py"))
    assert len(py_files) >= 6
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden, f"Forbidden import '{top}' in {path.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in forbidden, f"Forbidden import '{top}' in {path.name}"


# ---------------------------------------------------------------------------
# 2. Central finite-difference gradient checking (< 1e-7)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("hidden_act", ["sigmoid", "tanh", "relu", "leaky_relu"])
@pytest.mark.parametrize("n_out,out_act", [(7, "softmax"), (8, "softmax"), (1, "sigmoid"), (4, "sigmoid")])
def test_gradient_check_all_activations_and_outputs(hidden_act: str, n_out: int, out_act: str):
    rng = np.random.default_rng(17)
    n_in, h1, h2, m = 4, 5, 4, 6
    model = NeuralNetwork(
        layer_dims=[n_in, h1, h2, n_out],
        activations=[hidden_act, hidden_act, out_act],
        initialization="xavier",
        seed=19,
        dtype=np.float64,
    )
    # Shift inputs slightly to stay away from ReLU/LeakyReLU kinks at 0
    A0 = rng.normal(0.0, 0.7, size=(n_in, m)) + 0.15
    if out_act == "softmax":
        y_idx = rng.integers(0, n_out, size=m)
        Y = one_hot_encode(y_idx, n_out, dtype=np.float64)
    else:
        Y = rng.integers(0, 2, size=(n_out, m)).astype(np.float64)

    rel_err = _finite_diff_rel_error(model, A0, Y, eps=1e-6)
    assert rel_err < 1e-7, f"Gradcheck failed for {hidden_act}/{out_act} (n_out={n_out}): rel_err={rel_err}"


def test_gradient_check_l1_l2_and_inverted_dropout():
    rng = np.random.default_rng(29)
    n_in, h1, h2, n_out, m = 4, 6, 5, 7, 5
    model = NeuralNetwork(
        layer_dims=[n_in, h1, h2, n_out],
        activations=["tanh", "leaky_relu", "softmax"],
        initialization="he",
        l1_lambda=0.05,
        l2_lambda=0.1,
        dropout_rate=0.3,
        seed=31,
        dtype=np.float64,
    )
    # Ensure no weight is near 0 (away from L1 kink)
    for l in range(1, model.num_layers + 1):
        W = model.parameters[f"W{l}"]
        W[np.abs(W) < 0.05] += 0.15

    A0 = rng.normal(0.2, 0.6, size=(n_in, m))
    Y = one_hot_encode(rng.integers(0, n_out, size=m), n_out, dtype=np.float64)

    keep_prob = 1.0 - model.dropout_rate
    masks = {
        "D1": (rng.random((h1, m)) < keep_prob).astype(np.float64) / keep_prob,
        "D2": (rng.random((h2, m)) < keep_prob).astype(np.float64) / keep_prob,
    }
    rel_err = _finite_diff_rel_error(model, A0, Y, eps=1e-6, dropout_masks=masks)
    assert rel_err < 1e-7, f"Gradcheck with L1+L2+dropout failed: rel_err={rel_err}"


# ---------------------------------------------------------------------------
# 3. Numerical stability & shapes & initializers
# ---------------------------------------------------------------------------

def test_extreme_logit_stability():
    Z_ext = np.array([[1000.0, -1000.0], [999.0, -999.0], [0.0, 1000.0]], dtype=np.float64)
    P = softmax(Z_ext, axis=0)
    LP = log_softmax(Z_ext, axis=0)
    assert np.all(np.isfinite(P))
    assert np.all(np.isfinite(LP))
    assert np.allclose(np.sum(P, axis=0), 1.0)

    Y = one_hot_encode(np.array([0, 2]), 3, dtype=np.float64)
    cce = categorical_cross_entropy_from_logits(Z_ext, Y)
    assert np.isfinite(cce) and cce >= 0.0

    S = sigmoid(np.array([[-1000.0, 0.0, 1000.0]], dtype=np.float64))
    assert np.all(np.isfinite(S))
    assert np.all((S >= 0.0) & (S <= 1.0))

    bce = binary_cross_entropy_from_logits(
        np.array([[-1000.0, 1000.0, 0.0]]),
        np.array([[0.0, 1.0, 1.0]]),
    )
    assert np.isfinite(bce) and bce >= 0.0


def test_parameter_shapes_and_initializers():
    dims = [12, 32, 16, 7]
    for method in ("random", "xavier", "he"):
        params = initialize_parameters(dims, method=method, seed=7, dtype=np.float64)
        for l in range(1, len(dims)):
            assert params[f"W{l}"].shape == (dims[l], dims[l - 1])
            assert params[f"b{l}"].shape == (dims[l], 1)
            assert np.all(params[f"b{l}"] == 0.0)

    # Rough variance ordering: random (1e-4) < xavier (1/n_in) < he (2/n_in)
    n_in = 500
    w_rand = initialize_parameters([n_in, 200], "random", seed=1)["W1"]
    w_xav = initialize_parameters([n_in, 200], "xavier", seed=1)["W1"]
    w_he = initialize_parameters([n_in, 200], "he", seed=1)["W1"]
    assert np.var(w_rand) < np.var(w_xav) < np.var(w_he)
    assert abs(np.var(w_xav) - 1.0 / n_in) < 5e-4
    assert abs(np.var(w_he) - 2.0 / n_in) < 1e-3


# ---------------------------------------------------------------------------
# 4. All 6 optimizers, identical start, final partial batch, Adam bias corr
# ---------------------------------------------------------------------------

def test_all_six_optimizers_update_counts_and_convergence():
    X, y = _make_toy_classification(n_samples=22, n_features=6, n_classes=7, seed=42)
    base_params = initialize_parameters([6, 16, 7], method="he", seed=42, dtype=np.float64)
    epochs = 15
    batch_size = 6  # 22 % 6 == 4 (explicitly tests final partial batch!)

    expected_updates = {
        "batch_gd": epochs * 1,
        "sgd": epochs * 22,
        "mini_batch_gd": epochs * math.ceil(22 / batch_size),
        "momentum": epochs * math.ceil(22 / batch_size),
        "rmsprop": epochs * math.ceil(22 / batch_size),
        "adam": epochs * math.ceil(22 / batch_size),
    }

    lr_map = {
        "batch_gd": 0.2,
        "sgd": 0.05,
        "mini_batch_gd": 0.15,
        "momentum": 0.15,
        "rmsprop": 0.02,
        "adam": 0.05,
    }

    for opt_name in SUPPORTED_OPTIMIZERS:
        model = NeuralNetwork(
            layer_dims=[6, 16, 7],
            activations=["relu", "softmax"],
            optimizer=opt_name,
            learning_rate=lr_map[opt_name],
            seed=42,
            initial_parameters=copy_parameters(base_params),
        )
        # Verify exact identical starting weights before training
        for k, v in base_params.items():
            assert np.array_equal(model.parameters[k], v)

        hist = model.fit(X, y, epochs=epochs, batch_size=batch_size, verbose=False)
        assert model.total_updates == expected_updates[opt_name], opt_name
        assert hist["updates"][-1] == expected_updates[opt_name]
        assert hist["train_data_loss"][-1] < hist["train_data_loss"][0], opt_name
        assert all(s == 0 for s in hist["nonfinite_steps"])


def test_adam_bias_correction_step_one():
    params = {"W1": np.array([[1.0, -2.0]]), "b1": np.array([[0.5]])}
    grads = {"dW1": np.array([[0.3, -0.4]]), "db1": np.array([[0.2]])}
    opt = Optimizer(name="adam", learning_rate=0.01, beta1=0.9, beta2=0.999, eps=1e-8)
    updated = opt.step(copy_parameters(params), grads, num_layers=1)

    # At t=1 with bias correction: V_corr = dW, S_corr = dW^2, so step ≈ sign(dW) * lr
    expected_W = params["W1"] - 0.01 * grads["dW1"] / (np.abs(grads["dW1"]) + 1e-8)
    expected_b = params["b1"] - 0.01 * grads["db1"] / (np.abs(grads["db1"]) + 1e-8)
    assert np.allclose(updated["W1"], expected_W, atol=1e-10)
    assert np.allclose(updated["b1"], expected_b, atol=1e-10)


# ---------------------------------------------------------------------------
# 5. Inverted dropout, early stopping, replay, sparse, save/load, float32
# ---------------------------------------------------------------------------

def test_inverted_dropout_scales_and_disables_at_inference():
    model = NeuralNetwork(
        layer_dims=[10, 200, 7],
        activations=["relu", "softmax"],
        dropout_rate=0.5,
        seed=99,
    )
    A0 = np.ones((10, 50), dtype=np.float64)
    _, c_eval = model.forward_propagation(A0, training=False)
    assert "D1" not in c_eval

    rng = np.random.default_rng(99)
    _, c_train = model.forward_propagation(A0, training=True, rng=rng)
    assert "D1" in c_train
    # Expected mean with inverted dropout matches un-dropped activation mean closely
    ratio = np.mean(c_train["A1"]) / np.mean(c_eval["A1"])
    assert 0.9 < ratio < 1.1
    # Verify deterministic inference
    p1 = model.predict_proba(A0.T)
    p2 = model.predict_proba(A0.T)
    assert np.array_equal(p1, p2)


def test_early_stopping_restores_best_checkpoint():
    X, y = _make_toy_classification(n_samples=120, n_features=8, n_classes=8, seed=10)
    X_tr, y_tr = X[:80], y[:80]
    X_va, y_va = X[80:], y[80:]

    model = NeuralNetwork(
        layer_dims=[8, 32, 8],
        activations=["relu", "softmax"],
        optimizer="adam",
        learning_rate=0.05,
        seed=10,
    )
    hist = model.fit(
        X_tr,
        y_tr,
        X_val=X_va,
        y_val=y_va,
        epochs=150,
        batch_size=16,
        early_stopping=True,
        patience=5,
        verbose=False,
    )
    assert model.best_epoch is not None
    assert model.best_val_loss is not None
    assert len(hist["epoch"]) <= 150
    # Restored weights must match best_val_loss recorded during training
    reloaded_val_loss, _ = model._evaluate_batched(X_va, model._prepare_targets(y_va))
    assert np.isclose(reloaded_val_loss, model.best_val_loss, atol=1e-10)


def test_seeded_replay_exact_parity():
    X, y = _make_toy_classification(n_samples=40, n_features=6, n_classes=7, seed=5)
    m1 = NeuralNetwork([6, 16, 7], ["relu", "softmax"], dropout_rate=0.2, seed=77)
    m2 = NeuralNetwork([6, 16, 7], ["relu", "softmax"], dropout_rate=0.2, seed=77)
    h1 = m1.fit(X, y, epochs=8, batch_size=12, verbose=False)
    h2 = m2.fit(X, y, epochs=8, batch_size=12, verbose=False)
    assert h1["train_data_loss"] == h2["train_data_loss"]
    assert np.array_equal(m1.predict_proba(X), m2.predict_proba(X))


def test_save_and_load_exact_parity(tmp_path: Path):
    X, y = _make_toy_classification(n_samples=40, n_features=6, n_classes=8, seed=8)
    for dt in (np.float64, np.float32):
        model = NeuralNetwork(
            layer_dims=[6, 12, 8],
            activations=["tanh", "softmax"],
            optimizer="adam",
            learning_rate=0.01,
            seed=12,
            dtype=dt,
            class_names=[f"dept_{i}" for i in range(8)],
        )
        model.fit(X, y, epochs=5, batch_size=16, verbose=False)
        prefix = tmp_path / f"ckpt_{dt.__name__}"
        w_path, m_path = model.save(prefix)
        assert w_path.exists() and m_path.exists()

        reloaded = NeuralNetwork.load(prefix)
        assert reloaded.dtype == np.dtype(dt)
        assert reloaded.class_names == model.class_names
        assert np.array_equal(model.predict_proba(X), reloaded.predict_proba(X))
        assert np.array_equal(model.predict(X), reloaded.predict(X))


def test_float32_stays_float32():
    X, y = _make_toy_classification(n_samples=32, n_features=6, n_classes=7, seed=3)
    model = NeuralNetwork([6, 12, 7], ["relu", "softmax"], optimizer="adam", dtype=np.float32, seed=3)
    model.fit(X.astype(np.float32), y, epochs=3, batch_size=16, verbose=False)
    assert model.parameters["W1"].dtype == np.float32
    assert model.optimizer.VdW["W1"].dtype == np.float32
    assert model.optimizer.SdW["W1"].dtype == np.float32
    assert model.predict_proba(X.astype(np.float32)).dtype == np.float32


def test_sparse_duck_typed_batches():
    class FakeSparse:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr
            self.shape = arr.shape

        def __getitem__(self, key):
            return FakeSparse(self._arr[key])

        def toarray(self) -> np.ndarray:
            return self._arr.copy()

    X, y = _make_toy_classification(n_samples=30, n_features=5, n_classes=7, seed=21)
    X_sp = FakeSparse(X)
    model = NeuralNetwork([5, 10, 7], ["relu", "softmax"], optimizer="adam", learning_rate=0.05, seed=21)
    hist = model.fit(X_sp, y, X_val=X_sp, y_val=y, epochs=10, batch_size=8, verbose=False)
    assert hist["train_data_loss"][-1] < hist["train_data_loss"][0]
    probs = model.predict_proba(X_sp)
    assert probs.shape == (30, 7)


# ---------------------------------------------------------------------------
# 6. Custom tuning (Random Search & Grid Search on validation only)
# ---------------------------------------------------------------------------

def test_random_and_grid_search():
    X, y = _make_toy_classification(n_samples=70, n_features=5, n_classes=7, seed=11)
    X_tr, y_tr, X_va, y_va = X[:50], y[:50], X[50:], y[50:]

    mini_space = {
        "num_hidden_layers": [1, 2],
        "neurons_per_layer": [8, 16],
        "learning_rate": [0.05, 0.01],
        "batch_size": [16],
        "epochs": [10],
        "activation": ["relu", "tanh"],
        "initialization": ["he", "xavier"],
        "optimizer": ["adam", "momentum"],
        "momentum_beta": [0.9],
    }
    best_r, trials_r = random_search(
        X_tr, y_tr, X_va, y_va, n_output=7, search_space=mini_space, n_trials=4, seed=42
    )
    assert len(trials_r) == 4
    assert best_r is not None and best_r["status"] == "ok"

    grid_space = {
        "num_hidden_layers": [1],
        "neurons_per_layer": [8, 16],
        "learning_rate": [0.05],
        "batch_size": [16],
        "epochs": [10],
        "activation": ["relu"],
        "initialization": ["he"],
        "optimizer": ["adam"],
    }
    best_g, trials_g = grid_search(X_tr, y_tr, X_va, y_va, n_output=7, param_grid=grid_space, seed=42)
    assert len(trials_g) == 2
    assert best_g is not None and best_g["status"] == "ok"
