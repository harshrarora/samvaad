"""Configurable Deep Neural Network implemented purely in NumPy (UCS551 Tasks 5-8).

Follows Dr. Jasmeet Singh's Deep Learning I-VI notation internally:
  - A0: (n_0, m)  [features x batch_size]
  - W_l: (n_l, n_{l-1}),  b_l: (n_l, 1)
  - Z_l = W_l @ A_{l-1} + b_l,  A_l = g_l(Z_l)
  - Public API accepts standard (n_samples, n_features) dense or sparse inputs.

Zero deep learning, autograd, or sklearn MLP dependencies.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from .activations import apply_activation
from .activations import apply_activation_backward
from .initializers import copy_parameters, initialize_parameters
from .losses import (
    binary_cross_entropy_from_logits,
    categorical_cross_entropy_from_logits,
    one_hot_encode,
    regularization_penalty,
)
from .optimizers import Optimizer, resolve_batch_size


def _to_dense(X: Any, dtype: np.dtype) -> np.ndarray:
    """Convert dense array or scipy-like sparse slice to contiguous NumPy ndarray."""
    if hasattr(X, "toarray"):
        return np.asarray(X.toarray(), dtype=dtype)
    return np.asarray(X, dtype=dtype)


class NeuralNetwork:
    """Configurable fully connected DNN trained from scratch using NumPy."""

    def __init__(
        self,
        layer_dims: list[int] | tuple[int, ...],
        activations: list[str] | tuple[str, ...],
        initialization: str = "he",
        optimizer: str = "adam",
        learning_rate: float = 0.001,
        beta: float = 0.9,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        loss: str | None = None,
        l1_lambda: float = 0.0,
        l2_lambda: float = 0.0,
        dropout_rate: float = 0.0,
        seed: int = 42,
        dtype: type | np.dtype = np.float64,
        class_names: list[str] | None = None,
        initial_parameters: dict[str, np.ndarray] | None = None,
    ) -> None:
        if len(layer_dims) < 2:
            raise ValueError("layer_dims must have at least [n_input, n_output].")
        if len(activations) != len(layer_dims) - 1:
            raise ValueError(
                f"Expected {len(layer_dims) - 1} activations for layer_dims={layer_dims}, "
                f"got {len(activations)}."
            )
        if not (0.0 <= dropout_rate < 1.0):
            raise ValueError("dropout_rate must be in [0.0, 1.0).")
        if l1_lambda < 0.0 or l2_lambda < 0.0:
            raise ValueError("Regularization lambdas must be >= 0.")

        self.layer_dims = [int(d) for d in layer_dims]
        self.num_layers = len(self.layer_dims) - 1
        self.activations = [a.lower() for a in activations]
        self.initialization = initialization.lower()
        self.l1_lambda = float(l1_lambda)
        self.l2_lambda = float(l2_lambda)
        self.dropout_rate = float(dropout_rate)
        self.seed = int(seed)
        self.dtype = np.dtype(dtype)
        self.class_names = list(class_names) if class_names is not None else None

        output_act = self.activations[-1]
        if loss is None:
            if output_act == "softmax":
                self.loss_name = "cce"
            elif output_act == "sigmoid":
                self.loss_name = "bce"
            else:
                raise ValueError("Output activation must be 'softmax' or 'sigmoid' when loss is None.")
        else:
            self.loss_name = loss.lower()

        if self.loss_name == "cce" and output_act != "softmax":
            raise ValueError("CCE loss requires 'softmax' output activation.")
        if self.loss_name == "bce" and output_act != "sigmoid":
            raise ValueError("BCE loss requires 'sigmoid' output activation.")
        if self.loss_name not in ("cce", "bce"):
            raise ValueError(f"Unsupported loss '{loss}'. Choose 'cce' or 'bce'.")

        self.optimizer = Optimizer(
            name=optimizer,
            learning_rate=learning_rate,
            beta=beta,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
        )

        if initial_parameters is not None:
            self.parameters = {
                k: np.asarray(v, dtype=self.dtype).copy()
                for k, v in initial_parameters.items()
            }
            self._validate_parameter_shapes()
        else:
            self.parameters = initialize_parameters(
                self.layer_dims,
                method=self.initialization,
                seed=self.seed,
                dtype=self.dtype,
            )

        self.history: dict[str, list[Any]] = {}
        self.total_updates: int = 0
        self.best_epoch: int | None = None
        self.best_val_loss: float | None = None

    def _validate_parameter_shapes(self) -> None:
        for l in range(1, self.num_layers + 1):
            expected_W = (self.layer_dims[l], self.layer_dims[l - 1])
            expected_b = (self.layer_dims[l], 1)
            if self.parameters[f"W{l}"].shape != expected_W:
                raise ValueError(
                    f"W{l} shape mismatch: expected {expected_W}, got {self.parameters[f'W{l}'].shape}"
                )
            if self.parameters[f"b{l}"].shape != expected_b:
                raise ValueError(
                    f"b{l} shape mismatch: expected {expected_b}, got {self.parameters[f'b{l}'].shape}"
                )

    def _prepare_targets(self, y: np.ndarray) -> np.ndarray:
        """Return column-major target matrix Y of shape (n_L, m)."""
        y_arr = np.asarray(y)
        n_out = self.layer_dims[-1]
        if y_arr.ndim == 2 or self.loss_name == "bce":
            if not np.isfinite(y_arr).all() or np.any((y_arr < 0) | (y_arr > 1)):
                raise ValueError("Target probabilities must be finite and in [0, 1].")
            if self.loss_name == "cce" and not np.allclose(y_arr.sum(axis=1), 1.0):
                raise ValueError("Each categorical target must sum to 1.")
        if self.loss_name == "cce":
            if y_arr.ndim == 1:
                return one_hot_encode(y_arr, n_out, dtype=self.dtype)
            if y_arr.ndim == 2:
                # Accept either (m, C) or already-column-major (C, m)?
                # Always treat public API as (m, C) unless ambiguous check fails.
                if y_arr.shape[1] == n_out:
                    return np.asarray(y_arr.T, dtype=self.dtype)
                raise ValueError(f"Expected one-hot y shape (n_samples, {n_out}), got {y_arr.shape}.")
            raise ValueError(f"Invalid target shape {y_arr.shape} for CCE.")
        else:  # bce
            if y_arr.ndim == 1:
                if n_out != 1:
                    raise ValueError(f"1D binary targets require output dim 1, got {n_out}.")
                return y_arr.reshape(1, -1).astype(self.dtype)
            if y_arr.ndim == 2 and y_arr.shape[1] == n_out:
                return np.asarray(y_arr.T, dtype=self.dtype)
            raise ValueError(f"Expected binary/multi-label y shape (n_samples, {n_out}), got {y_arr.shape}.")

    def forward_propagation(
        self,
        A0: np.ndarray,
        training: bool = False,
        rng: np.random.Generator | None = None,
        dropout_masks: dict[str, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Run forward pass on column-major A0 of shape (n_0, m).

        Returns (AL, cache). When training=True and dropout_rate > 0, applies
        inverted dropout (keep_prob = 1 - dropout_rate) to hidden layers only.
        """
        cache: dict[str, np.ndarray] = {"A0": A0}
        A_prev = A0
        keep_prob = self.dtype.type(1.0 - self.dropout_rate)

        for l in range(1, self.num_layers + 1):
            W = self.parameters[f"W{l}"]
            b = self.parameters[f"b{l}"]
            Z = W @ A_prev + b
            A = apply_activation(self.activations[l - 1], Z)

            is_hidden = l < self.num_layers
            if is_hidden and training and self.dropout_rate > 0.0:
                if dropout_masks is not None and f"D{l}" in dropout_masks:
                    D = dropout_masks[f"D{l}"].astype(self.dtype, copy=False)
                else:
                    if rng is None:
                        rng = np.random.default_rng(self.seed)
                    mask = (rng.random(A.shape) < float(keep_prob)).astype(self.dtype)
                    D = mask / keep_prob
                A = A * D
                cache[f"D{l}"] = D

            cache[f"Z{l}"] = Z
            cache[f"A{l}"] = A
            A_prev = A

        return cache[f"A{self.num_layers}"], cache

    def compute_loss(
        self,
        ZL: np.ndarray,
        Y: np.ndarray,
        include_regularization: bool = True,
    ) -> float:
        """Compute numerically stable loss from final logits ZL and targets Y."""
        if self.loss_name == "cce":
            data_loss = categorical_cross_entropy_from_logits(ZL, Y)
        else:
            data_loss = binary_cross_entropy_from_logits(ZL, Y)

        if not include_regularization:
            return data_loss
        reg = regularization_penalty(
            self.parameters,
            num_layers=self.num_layers,
            m=Y.shape[1],
            l1_lambda=self.l1_lambda,
            l2_lambda=self.l2_lambda,
        )
        return data_loss + reg

    def backward_propagation(
        self,
        cache: dict[str, np.ndarray],
        Y: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Compute manual gradients dW_l, db_l matching UCS551 DL-III/DL-VI slides.

        Output gradient uses exact simplified form dZ_L = A_L - Y (valid for both
        Softmax+CCE and Sigmoid+BCE), averaged once over batch size m.
        """
        m = Y.shape[1]
        inv_m = self.dtype.type(1.0 / m)
        l1_coeff = self.dtype.type(self.l1_lambda / m)
        l2_coeff = self.dtype.type(self.l2_lambda / m)

        grads: dict[str, np.ndarray] = {}
        AL = cache[f"A{self.num_layers}"]
        dZ = AL - Y

        for l in reversed(range(1, self.num_layers + 1)):
            A_prev = cache[f"A{l - 1}"]
            W = self.parameters[f"W{l}"]

            dW = (dZ @ A_prev.T) * inv_m
            if self.l2_lambda > 0.0:
                dW = dW + l2_coeff * W
            if self.l1_lambda > 0.0:
                dW = dW + l1_coeff * np.sign(W).astype(self.dtype, copy=False)
            db = np.sum(dZ, axis=1, keepdims=True) * inv_m

            grads[f"dW{l}"] = dW
            grads[f"db{l}"] = db

            if l > 1:
                dA_prev = W.T @ dZ
                mask_key = f"D{l - 1}"
                if mask_key in cache:
                    # Apply exact same inverted-dropout scaled mask used in forward pass
                    dA_prev = dA_prev * cache[mask_key]
                Z_prev = cache[f"Z{l - 1}"]
                A_prev_act = cache[f"A{l - 1}"]
                dZ = apply_activation_backward(
                    self.activations[l - 2],
                    dA_prev,
                    Z_prev,
                    A=A_prev_act if mask_key not in cache else None,
                )

        return grads

    def _compute_grad_norm(self, grads: dict[str, np.ndarray]) -> float:
        total = 0.0
        for l in range(1, self.num_layers + 1):
            total += float(np.sum(grads[f"dW{l}"] ** 2) + np.sum(grads[f"db{l}"] ** 2))
        return math.sqrt(total)

    def _evaluate_batched(
        self,
        X: Any,
        Y: np.ndarray,
        eval_batch_size: int = 512,
    ) -> tuple[float, float]:
        """Compute unregularized data loss and accuracy without mutating dropout/optimizer."""
        n_samples = X.shape[0]
        total_loss = 0.0
        correct = 0

        for start in range(0, n_samples, eval_batch_size):
            end = min(start + eval_batch_size, n_samples)
            batch_m = end - start
            A0 = _to_dense(X[start:end], self.dtype).T
            Yb = Y[:, start:end]
            AL, cache = self.forward_propagation(A0, training=False)
            ZL = cache[f"Z{self.num_layers}"]
            total_loss += self.compute_loss(ZL, Yb, include_regularization=False) * batch_m

            if self.loss_name == "cce":
                preds = np.argmax(AL, axis=0)
                trues = np.argmax(Yb, axis=0)
                correct += int(np.sum(preds == trues))
            else:
                preds = (AL >= 0.5).astype(np.int64)
                trues = (Yb >= 0.5).astype(np.int64)
                if Yb.shape[0] == 1:
                    correct += int(np.sum(preds == trues))
                else:
                    # Exact-match subset accuracy for multi-label BCE
                    correct += int(np.sum(np.all(preds == trues, axis=0)))

        return total_loss / n_samples, correct / n_samples

    def fit(
        self,
        X_train: Any,
        y_train: np.ndarray,
        X_val: Any | None = None,
        y_val: np.ndarray | None = None,
        epochs: int = 50,
        batch_size: int | None = 32,
        early_stopping: bool = False,
        patience: int = 10,
        min_delta: float = 1e-5,
        eval_batch_size: int = 512,
        verbose: bool = False,
        record_every: int = 1,
    ) -> dict[str, list[Any]]:
        """Train the network and return complete logged history."""
        n_samples = X_train.shape[0]
        if n_samples == 0:
            raise ValueError("X_train must be non-empty.")
        if X_train.shape[1] != self.layer_dims[0]:
            raise ValueError(
                f"Input feature mismatch: expected {self.layer_dims[0]}, got {X_train.shape[1]}."
            )

        if min(epochs, eval_batch_size, record_every) < 1:
            raise ValueError("epochs, eval_batch_size and record_every must be positive.")
        Y_train = self._prepare_targets(y_train)
        if Y_train.shape[1] != n_samples:
            raise ValueError("Training features and targets must have equal row counts.")
        has_val = X_val is not None and y_val is not None
        if (X_val is None) != (y_val is None):
            raise ValueError("Provide both X_val and y_val, or neither.")
        Y_val = self._prepare_targets(y_val) if has_val else None

        if has_val and (X_val.shape[0] == 0 or X_val.shape != (Y_val.shape[1], self.layer_dims[0])):
            raise ValueError("Validation features must be nonempty and match targets and input width.")
        if early_stopping and not has_val:
            raise ValueError("early_stopping=True requires X_val and y_val.")

        eff_batch_size = resolve_batch_size(self.optimizer.name, batch_size, n_samples)
        rng = np.random.default_rng(self.seed)

        history: dict[str, list[Any]] = {
            "epoch": [],
            "train_loss": [],
            "train_data_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
            "grad_norm": [],
            "updates": [],
            "elapsed_sec": [],
            "nonfinite_steps": [],
            "batch_size": [eff_batch_size],
            "seed": [self.seed],
        }

        best_val_loss = float("inf")
        best_params = copy_parameters(self.parameters)
        best_epoch = 0
        no_improve = 0
        total_start = time.perf_counter()

        for epoch in range(1, int(epochs) + 1):
            epoch_nonfinite = 0
            last_grad_norm = 0.0
            batch_loss_sum = 0.0

            if self.optimizer.name == "batch_gd":
                order = np.arange(n_samples)
            else:
                order = rng.permutation(n_samples)

            for start in range(0, n_samples, eff_batch_size):
                idx = order[start : start + eff_batch_size]
                batch_m = idx.size
                A0 = _to_dense(X_train[idx], self.dtype).T
                Yb = Y_train[:, idx]

                AL, cache = self.forward_propagation(A0, training=True, rng=rng)
                ZL = cache[f"Z{self.num_layers}"]
                batch_loss = self.compute_loss(ZL, Yb, include_regularization=True)
                grads = self.backward_propagation(cache, Yb)

                grad_norm = self._compute_grad_norm(grads)
                if not np.isfinite(batch_loss) or not np.isfinite(grad_norm):
                    raise FloatingPointError(f"Nonfinite loss or gradient at epoch {epoch}, batch offset {start}.")

                self.parameters = self.optimizer.step(self.parameters, grads, self.num_layers)
                self.total_updates += 1
                last_grad_norm = grad_norm
                batch_loss_sum += batch_loss * batch_m

            should_log = (epoch % record_every == 0) or (epoch == epochs) or (epoch == 1)
            if should_log or early_stopping:
                train_data_loss, train_acc = self._evaluate_batched(X_train, Y_train, eval_batch_size)
                train_loss = batch_loss_sum / n_samples
                if has_val and Y_val is not None:
                    val_loss, val_acc = self._evaluate_batched(X_val, Y_val, eval_batch_size)
                else:
                    val_loss, val_acc = float("nan"), float("nan")

                elapsed = time.perf_counter() - total_start
                if should_log:
                    history["epoch"].append(epoch)
                    history["train_loss"].append(float(train_loss))
                    history["train_data_loss"].append(float(train_data_loss))
                    history["train_acc"].append(float(train_acc))
                    history["val_loss"].append(float(val_loss))
                    history["val_acc"].append(float(val_acc))
                    history["grad_norm"].append(float(last_grad_norm))
                    history["updates"].append(int(self.total_updates))
                    history["elapsed_sec"].append(float(elapsed))
                    history["nonfinite_steps"].append(int(epoch_nonfinite))

                if verbose and should_log:
                    msg = (
                        f"Epoch {epoch:3d}/{epochs} | "
                        f"train_loss={train_loss:.4f} acc={train_acc:.4f}"
                    )
                    if has_val:
                        msg += f" | val_loss={val_loss:.4f} acc={val_acc:.4f}"
                    print(msg)

                if has_val and np.isfinite(val_loss) and val_loss < best_val_loss - min_delta:
                    best_val_loss = val_loss
                    best_params = copy_parameters(self.parameters)
                    best_epoch = epoch
                    no_improve = 0
                elif early_stopping:
                    no_improve += 1
                    if no_improve >= patience:
                        if verbose:
                            print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}, val_loss={best_val_loss:.4f}).")
                        break

        if early_stopping and best_epoch > 0:
            self.parameters = best_params
            self.best_epoch = best_epoch
            self.best_val_loss = float(best_val_loss)
        elif has_val and best_epoch > 0:
            self.best_epoch = best_epoch
            self.best_val_loss = float(best_val_loss)

        self.history = history
        return history

    def predict_proba(self, X: Any, batch_size: int = 512) -> np.ndarray:
        """Predict probabilities with shape (n_samples, n_outputs)."""
        if batch_size < 1:
            raise ValueError("Prediction batch size must be positive.")
        n_samples = X.shape[0]
        n_out = self.layer_dims[-1]
        probs = np.empty((n_samples, n_out), dtype=self.dtype)

        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            A0 = _to_dense(X[start:end], self.dtype).T
            AL, _ = self.forward_propagation(A0, training=False)
            probs[start:end] = AL.T

        return probs

    def predict(self, X: Any, threshold: float = 0.5, batch_size: int = 512) -> np.ndarray:
        """Predict class indices (CCE) or binary labels (BCE)."""
        probs = self.predict_proba(X, batch_size=batch_size)
        if self.loss_name == "cce":
            return np.argmax(probs, axis=1)
        preds = (probs >= threshold).astype(np.int64)
        return preds.ravel() if self.layer_dims[-1] == 1 else preds

    def save(self, path_prefix: str | Path) -> tuple[Path, Path]:
        """Save weights (.npz) and architecture/metadata (.json) safely without pickle."""
        prefix = Path(path_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        weights_path = prefix.with_suffix(".npz")
        meta_path = prefix.with_suffix(".json")

        np.savez(weights_path, **self.parameters)
        meta = {
            "layer_dims": self.layer_dims,
            "activations": self.activations,
            "initialization": self.initialization,
            "loss_name": self.loss_name,
            "l1_lambda": self.l1_lambda,
            "l2_lambda": self.l2_lambda,
            "dropout_rate": self.dropout_rate,
            "seed": self.seed,
            "dtype": str(self.dtype),
            "class_names": self.class_names,
            "optimizer": self.optimizer.get_config(),
            "total_updates": self.total_updates,
            "best_epoch": self.best_epoch,
            "best_val_loss": self.best_val_loss,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return weights_path, meta_path

    @classmethod
    def load(cls, path_prefix: str | Path) -> "NeuralNetwork":
        """Reload a saved NeuralNetwork checkpoint with exact dtype and weights."""
        prefix = Path(path_prefix)
        weights_path = prefix.with_suffix(".npz")
        meta_path = prefix.with_suffix(".json")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        opt = meta["optimizer"]
        with np.load(weights_path, allow_pickle=False) as data:
            params = {k: data[k].copy() for k in data.files}

        model = cls(
            layer_dims=meta["layer_dims"],
            activations=meta["activations"],
            initialization=meta["initialization"],
            optimizer=opt["name"],
            learning_rate=opt["learning_rate"],
            beta=opt["beta"],
            beta1=opt["beta1"],
            beta2=opt["beta2"],
            eps=opt["eps"],
            loss=meta["loss_name"],
            l1_lambda=meta["l1_lambda"],
            l2_lambda=meta["l2_lambda"],
            dropout_rate=meta["dropout_rate"],
            seed=meta["seed"],
            dtype=np.dtype(meta["dtype"]),
            class_names=meta.get("class_names"),
            initial_parameters=params,
        )
        model.total_updates = int(meta.get("total_updates", 0))
        model.best_epoch = meta.get("best_epoch")
        model.best_val_loss = meta.get("best_val_loss")
        return model
