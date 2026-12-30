"""Dual-head Multi-Task DNN implemented purely in NumPy (Blueprint Variant 6).

Architecture (column-major internal shapes matching UCS551 DL-I to DL-VI):
  A0: (n_0, m) -> shared dense layers [W1..WS] -> A_shared: (n_S, m)
    -> Language head (W_lang, b_lang) -> softmax -> A_lang: (n_lang, m)
    -> Department head (W_dept, b_dept) -> softmax -> A_dept: (n_dept, m)

Joint objective (Blueprint p. 10):
  L_total = lam * L_lang + (1 - lam) * L_dept
  grad_shared = lam * grad_lang + (1 - lam) * grad_dept

Only NumPy and Python stdlib are imported.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from .activations import apply_activation, apply_activation_backward
from .initializers import copy_parameters
from .losses import (
    categorical_cross_entropy_from_logits,
    one_hot_encode,
    regularization_penalty,
)
from .optimizers import Optimizer, resolve_batch_size


def _to_dense(X: Any, dtype: np.dtype) -> np.ndarray:
    if hasattr(X, "toarray"):
        return np.asarray(X.toarray(), dtype=dtype)
    return np.asarray(X, dtype=dtype)


class MultiTaskDNN:
    """Shared-trunk NumPy DNN with separate language and department softmax heads."""

    def __init__(
        self,
        shared_dims: list[int] | tuple[int, ...],
        n_lang: int = 7,
        n_dept: int = 8,
        hidden_activation: str = "relu",
        initialization: str = "he",
        optimizer: str = "adam",
        learning_rate: float = 0.001,
        beta: float = 0.9,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        task_lambda: float = 0.3,
        l1_lambda: float = 0.0,
        l2_lambda: float = 0.0,
        dropout_rate: float = 0.0,
        seed: int = 42,
        dtype: type | np.dtype = np.float64,
        lang_names: list[str] | None = None,
        dept_names: list[str] | None = None,
        initial_parameters: dict[str, np.ndarray] | None = None,
    ) -> None:
        if len(shared_dims) < 2:
            raise ValueError("shared_dims must include [n_input, hidden_1, ...].")
        if not (0.0 <= task_lambda <= 1.0):
            raise ValueError("task_lambda must be in [0.0, 1.0].")
        if not (0.0 <= dropout_rate < 1.0):
            raise ValueError("dropout_rate must be in [0.0, 1.0).")
        if l1_lambda < 0.0 or l2_lambda < 0.0:
            raise ValueError("Regularization lambdas must be >= 0.")

        self.shared_dims = [int(d) for d in shared_dims]
        self.num_shared_layers = len(self.shared_dims) - 1
        self.n_lang = int(n_lang)
        self.n_dept = int(n_dept)
        self.hidden_activation = hidden_activation.lower()
        self.initialization = initialization.lower()
        self.task_lambda = float(task_lambda)
        self.l1_lambda = float(l1_lambda)
        self.l2_lambda = float(l2_lambda)
        self.dropout_rate = float(dropout_rate)
        self.seed = int(seed)
        self.dtype = np.dtype(dtype)
        self.lang_names = list(lang_names) if lang_names is not None else None
        self.dept_names = list(dept_names) if dept_names is not None else None

        self.optimizer = Optimizer(
            name=optimizer,
            learning_rate=learning_rate,
            beta=beta,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
        )

        # Store parameters as flat W1..WS, b1..bS plus head slots W_{S+1}/b_{S+1} (lang)
        # and W_{S+2}/b_{S+2} (dept) so we can directly reuse Optimizer and penalty helpers.
        self._lang_idx = self.num_shared_layers + 1
        self._dept_idx = self.num_shared_layers + 2
        self._total_slots = self.num_shared_layers + 2

        if initial_parameters is not None:
            self.parameters = {
                k: np.asarray(v, dtype=self.dtype).copy()
                for k, v in initial_parameters.items()
            }
        else:
            self.parameters = self._init_params()

        self.history: dict[str, list[Any]] = {}
        self.total_updates: int = 0
        self.best_epoch: int | None = None
        self.best_val_loss: float | None = None

    def _scale(self, n_in: int) -> float:
        if self.initialization == "random":
            return 0.01
        if self.initialization == "xavier":
            return math.sqrt(1.0 / n_in)
        if self.initialization == "he":
            return math.sqrt(2.0 / n_in)
        raise ValueError(f"Unsupported initialization '{self.initialization}'.")

    def _init_params(self) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(self.seed)
        params: dict[str, np.ndarray] = {}

        for l in range(1, self.num_shared_layers + 1):
            n_out = self.shared_dims[l]
            n_in = self.shared_dims[l - 1]
            scale = self._scale(n_in)
            params[f"W{l}"] = (rng.standard_normal((n_out, n_in)) * scale).astype(self.dtype)
            params[f"b{l}"] = np.zeros((n_out, 1), dtype=self.dtype)

        n_shared = self.shared_dims[-1]
        head_scale = self._scale(n_shared)
        params[f"W{self._lang_idx}"] = (
            rng.standard_normal((self.n_lang, n_shared)) * head_scale
        ).astype(self.dtype)
        params[f"b{self._lang_idx}"] = np.zeros((self.n_lang, 1), dtype=self.dtype)

        params[f"W{self._dept_idx}"] = (
            rng.standard_normal((self.n_dept, n_shared)) * head_scale
        ).astype(self.dtype)
        params[f"b{self._dept_idx}"] = np.zeros((self.n_dept, 1), dtype=self.dtype)
        return params

    def forward_propagation(
        self,
        A0: np.ndarray,
        training: bool = False,
        rng: np.random.Generator | None = None,
        dropout_masks: dict[str, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Forward pass returning (A_lang, A_dept, cache)."""
        cache: dict[str, np.ndarray] = {"A0": A0}
        A_prev = A0
        keep_prob = self.dtype.type(1.0 - self.dropout_rate)

        for l in range(1, self.num_shared_layers + 1):
            Z = self.parameters[f"W{l}"] @ A_prev + self.parameters[f"b{l}"]
            A = apply_activation(self.hidden_activation, Z)
            if training and self.dropout_rate > 0.0:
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

        Z_lang = self.parameters[f"W{self._lang_idx}"] @ A_prev + self.parameters[f"b{self._lang_idx}"]
        Z_dept = self.parameters[f"W{self._dept_idx}"] @ A_prev + self.parameters[f"b{self._dept_idx}"]
        A_lang = apply_activation("softmax", Z_lang)
        A_dept = apply_activation("softmax", Z_dept)

        cache["Z_lang"] = Z_lang
        cache["A_lang"] = A_lang
        cache["Z_dept"] = Z_dept
        cache["A_dept"] = A_dept
        return A_lang, A_dept, cache

    def compute_loss(
        self,
        Z_lang: np.ndarray,
        Y_lang: np.ndarray,
        Z_dept: np.ndarray,
        Y_dept: np.ndarray,
        include_regularization: bool = True,
    ) -> tuple[float, float, float]:
        """Return (total_loss, lang_loss, dept_loss)."""
        l_lang = categorical_cross_entropy_from_logits(Z_lang, Y_lang)
        l_dept = categorical_cross_entropy_from_logits(Z_dept, Y_dept)
        total = self.task_lambda * l_lang + (1.0 - self.task_lambda) * l_dept
        if include_regularization:
            total += regularization_penalty(
                self.parameters,
                num_layers=self._total_slots,
                m=Y_dept.shape[1],
                l1_lambda=self.l1_lambda,
                l2_lambda=self.l2_lambda,
            )
        return float(total), float(l_lang), float(l_dept)

    def _add_reg_grad(self, dW: np.ndarray, W: np.ndarray, m: int) -> np.ndarray:
        if self.l2_lambda > 0.0:
            dW = dW + self.dtype.type(self.l2_lambda / m) * W
        if self.l1_lambda > 0.0:
            dW = dW + self.dtype.type(self.l1_lambda / m) * np.sign(W).astype(self.dtype, copy=False)
        return dW

    def backward_propagation(
        self,
        cache: dict[str, np.ndarray],
        Y_lang: np.ndarray,
        Y_dept: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Compute exact gradients for both heads and summed shared-trunk gradients."""
        m = Y_dept.shape[1]
        inv_m = self.dtype.type(1.0 / m)
        lam = self.dtype.type(self.task_lambda)
        one_minus_lam = self.dtype.type(1.0 - self.task_lambda)

        grads: dict[str, np.ndarray] = {}
        A_shared = cache[f"A{self.num_shared_layers}"]

        # Weighted head gradients
        dZ_lang = lam * (cache["A_lang"] - Y_lang)
        dZ_dept = one_minus_lam * (cache["A_dept"] - Y_dept)

        W_lang = self.parameters[f"W{self._lang_idx}"]
        W_dept = self.parameters[f"W{self._dept_idx}"]

        grads[f"dW{self._lang_idx}"] = self._add_reg_grad((dZ_lang @ A_shared.T) * inv_m, W_lang, m)
        grads[f"db{self._lang_idx}"] = np.sum(dZ_lang, axis=1, keepdims=True) * inv_m
        grads[f"dW{self._dept_idx}"] = self._add_reg_grad((dZ_dept @ A_shared.T) * inv_m, W_dept, m)
        grads[f"db{self._dept_idx}"] = np.sum(dZ_dept, axis=1, keepdims=True) * inv_m

        # Sum both head contributions once at the shared representation
        dA_prev = W_lang.T @ dZ_lang + W_dept.T @ dZ_dept

        for l in reversed(range(1, self.num_shared_layers + 1)):
            mask_key = f"D{l}"
            if mask_key in cache:
                dA_prev = dA_prev * cache[mask_key]
            dZ = apply_activation_backward(
                self.hidden_activation,
                dA_prev,
                cache[f"Z{l}"],
                A=cache[f"A{l}"] if mask_key not in cache else None,
            )
            A_in = cache[f"A{l - 1}"]
            W = self.parameters[f"W{l}"]
            grads[f"dW{l}"] = self._add_reg_grad((dZ @ A_in.T) * inv_m, W, m)
            grads[f"db{l}"] = np.sum(dZ, axis=1, keepdims=True) * inv_m
            if l > 1:
                dA_prev = W.T @ dZ

        return grads

    def _evaluate(
        self,
        X: Any,
        Y_lang: np.ndarray,
        Y_dept: np.ndarray,
        batch_size: int = 512,
    ) -> tuple[float, float, float, float, float]:
        n = X.shape[0]
        tot_loss = 0.0
        lang_loss_sum = 0.0
        dept_loss_sum = 0.0
        lang_ok = 0
        dept_ok = 0

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            bm = end - start
            A0 = _to_dense(X[start:end], self.dtype).T
            Yl = Y_lang[:, start:end]
            Yd = Y_dept[:, start:end]
            Al, Ad, cache = self.forward_propagation(A0, training=False)
            lt, ll, ld = self.compute_loss(
                cache["Z_lang"], Yl, cache["Z_dept"], Yd, include_regularization=False
            )
            tot_loss += lt * bm
            lang_loss_sum += ll * bm
            dept_loss_sum += ld * bm
            lang_ok += int(np.sum(np.argmax(Al, axis=0) == np.argmax(Yl, axis=0)))
            dept_ok += int(np.sum(np.argmax(Ad, axis=0) == np.argmax(Yd, axis=0)))

        return tot_loss / n, lang_loss_sum / n, dept_loss_sum / n, lang_ok / n, dept_ok / n

    def fit(
        self,
        X_train: Any,
        y_lang_train: np.ndarray,
        y_dept_train: np.ndarray,
        X_val: Any | None = None,
        y_lang_val: np.ndarray | None = None,
        y_dept_val: np.ndarray | None = None,
        epochs: int = 50,
        batch_size: int | None = 32,
        early_stopping: bool = False,
        patience: int = 10,
        min_delta: float = 1e-5,
        verbose: bool = False,
    ) -> dict[str, list[Any]]:
        """Train shared trunk and both classification heads."""
        n_samples = X_train.shape[0]
        if n_samples == 0 or epochs < 1:
            raise ValueError("Training requires data and at least one epoch.")
        if X_train.shape[1] != self.shared_dims[0]:
            raise ValueError(
                f"Input feature mismatch: expected {self.shared_dims[0]}, got {X_train.shape[1]}."
            )
        Y_lang_tr = one_hot_encode(y_lang_train, self.n_lang, dtype=self.dtype)
        Y_dept_tr = one_hot_encode(y_dept_train, self.n_dept, dtype=self.dtype)

        has_val = X_val is not None and y_lang_val is not None and y_dept_val is not None
        if Y_lang_tr.shape[1] != n_samples or Y_dept_tr.shape[1] != n_samples:
            raise ValueError("Training labels must match the input rows for both heads.")
        if not has_val and any(v is not None for v in (X_val, y_lang_val, y_dept_val)):
            raise ValueError("Provide all three validation arrays or none.")
        if early_stopping and not has_val:
            raise ValueError("early_stopping=True requires X_val, y_lang_val, and y_dept_val.")
        Y_lang_va = one_hot_encode(y_lang_val, self.n_lang, dtype=self.dtype) if has_val else None
        Y_dept_va = one_hot_encode(y_dept_val, self.n_dept, dtype=self.dtype) if has_val else None

        if has_val and (X_val.shape[0] == 0 or X_val.shape != (Y_lang_va.shape[1], self.shared_dims[0])
                        or Y_dept_va.shape[1] != X_val.shape[0]):
            raise ValueError("Validation inputs must be nonempty and aligned with both heads.")
        eff_batch = resolve_batch_size(self.optimizer.name, batch_size, n_samples)
        rng = np.random.default_rng(self.seed)

        history: dict[str, list[Any]] = {
            "epoch": [],
            "train_loss": [],
            "train_lang_loss": [],
            "train_dept_loss": [],
            "train_lang_acc": [],
            "train_dept_acc": [],
            "val_loss": [],
            "val_lang_acc": [],
            "val_dept_acc": [],
            "updates": [],
            "elapsed_sec": [],
        }

        best_val = float("inf")
        best_params = copy_parameters(self.parameters)
        best_epoch = 0
        no_improve = 0
        t0 = time.perf_counter()

        for epoch in range(1, int(epochs) + 1):
            order = np.arange(n_samples) if self.optimizer.name == "batch_gd" else rng.permutation(n_samples)
            for start in range(0, n_samples, eff_batch):
                idx = order[start : start + eff_batch]
                A0 = _to_dense(X_train[idx], self.dtype).T
                Yl = Y_lang_tr[:, idx]
                Yd = Y_dept_tr[:, idx]
                _, _, cache = self.forward_propagation(A0, training=True, rng=rng)
                grads = self.backward_propagation(cache, Yl, Yd)
                if not all(np.isfinite(g).all() for g in grads.values()):
                    raise FloatingPointError(f"Nonfinite gradient at epoch {epoch}, batch offset {start}.")
                self.parameters = self.optimizer.step(self.parameters, grads, self._total_slots)
                self.total_updates += 1

            tr_tot, tr_ll, tr_ld, tr_la, tr_da = self._evaluate(X_train, Y_lang_tr, Y_dept_tr)
            if has_val and Y_lang_va is not None and Y_dept_va is not None:
                va_tot, _, _, va_la, va_da = self._evaluate(X_val, Y_lang_va, Y_dept_va)
            else:
                va_tot, va_la, va_da = float("nan"), float("nan"), float("nan")

            history["epoch"].append(epoch)
            history["train_loss"].append(tr_tot)
            history["train_lang_loss"].append(tr_ll)
            history["train_dept_loss"].append(tr_ld)
            history["train_lang_acc"].append(tr_la)
            history["train_dept_acc"].append(tr_da)
            history["val_loss"].append(va_tot)
            history["val_lang_acc"].append(va_la)
            history["val_dept_acc"].append(va_da)
            history["updates"].append(int(self.total_updates))
            history["elapsed_sec"].append(float(time.perf_counter() - t0))

            if verbose and (epoch == 1 or epoch % 10 == 0 or epoch == epochs):
                print(
                    f"Epoch {epoch:3d}/{epochs} | loss={tr_tot:.4f} "
                    f"lang_acc={tr_la:.3f} dept_acc={tr_da:.3f}"
                    + (f" | val_loss={va_tot:.4f} val_dept_acc={va_da:.3f}" if has_val else "")
                )

            if has_val and np.isfinite(va_tot) and va_tot < best_val - min_delta:
                best_val = va_tot
                best_params = copy_parameters(self.parameters)
                best_epoch = epoch
                no_improve = 0
            elif early_stopping:
                no_improve += 1
                if no_improve >= patience:
                    break

        if early_stopping and best_epoch > 0:
            self.parameters = best_params
            self.best_epoch = best_epoch
            self.best_val_loss = float(best_val)
        elif has_val and best_epoch > 0:
            self.best_epoch = best_epoch
            self.best_val_loss = float(best_val)

        self.history = history
        return history

    def predict_proba(self, X: Any, batch_size: int = 512) -> tuple[np.ndarray, np.ndarray]:
        """Return (P_lang, P_dept) with shapes (n_samples, n_lang) and (n_samples, n_dept)."""
        if batch_size < 1:
            raise ValueError("Prediction batch size must be positive.")
        n = X.shape[0]
        p_lang = np.empty((n, self.n_lang), dtype=self.dtype)
        p_dept = np.empty((n, self.n_dept), dtype=self.dtype)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            A0 = _to_dense(X[start:end], self.dtype).T
            Al, Ad, _ = self.forward_propagation(A0, training=False)
            p_lang[start:end] = Al.T
            p_dept[start:end] = Ad.T
        return p_lang, p_dept

    def predict(self, X: Any, batch_size: int = 512) -> tuple[np.ndarray, np.ndarray]:
        """Return (pred_lang_indices, pred_dept_indices)."""
        p_lang, p_dept = self.predict_proba(X, batch_size=batch_size)
        return np.argmax(p_lang, axis=1), np.argmax(p_dept, axis=1)

    def save(self, path_prefix: str | Path) -> tuple[Path, Path]:
        """Save weights (.npz) and metadata (.json) without pickle."""
        prefix = Path(path_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        w_path = prefix.with_suffix(".npz")
        m_path = prefix.with_suffix(".json")
        np.savez(w_path, **self.parameters)
        meta = {
            "shared_dims": self.shared_dims,
            "n_lang": self.n_lang,
            "n_dept": self.n_dept,
            "hidden_activation": self.hidden_activation,
            "initialization": self.initialization,
            "task_lambda": self.task_lambda,
            "l1_lambda": self.l1_lambda,
            "l2_lambda": self.l2_lambda,
            "dropout_rate": self.dropout_rate,
            "seed": self.seed,
            "dtype": str(self.dtype),
            "lang_names": self.lang_names,
            "dept_names": self.dept_names,
            "optimizer": self.optimizer.get_config(),
            "total_updates": self.total_updates,
            "best_epoch": self.best_epoch,
            "best_val_loss": self.best_val_loss,
        }
        m_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return w_path, m_path

    @classmethod
    def load(cls, path_prefix: str | Path) -> "MultiTaskDNN":
        """Reload a saved MultiTaskDNN checkpoint."""
        prefix = Path(path_prefix)
        meta = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
        opt = meta["optimizer"]
        with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as data:
            params = {k: data[k].copy() for k in data.files}
        model = cls(
            shared_dims=meta["shared_dims"],
            n_lang=meta["n_lang"],
            n_dept=meta["n_dept"],
            hidden_activation=meta["hidden_activation"],
            initialization=meta["initialization"],
            optimizer=opt["name"],
            learning_rate=opt["learning_rate"],
            beta=opt["beta"],
            beta1=opt["beta1"],
            beta2=opt["beta2"],
            eps=opt["eps"],
            task_lambda=meta["task_lambda"],
            l1_lambda=meta["l1_lambda"],
            l2_lambda=meta["l2_lambda"],
            dropout_rate=meta["dropout_rate"],
            seed=meta["seed"],
            dtype=np.dtype(meta["dtype"]),
            lang_names=meta.get("lang_names"),
            dept_names=meta.get("dept_names"),
            initial_parameters=params,
        )
        model.total_updates = int(meta.get("total_updates", 0))
        model.best_epoch = meta.get("best_epoch")
        model.best_val_loss = meta.get("best_val_loss")
        return model
