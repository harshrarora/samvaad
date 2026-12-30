"""Custom seeded hyperparameter search for the pure-NumPy DNN (UCS551 Task 7).

Follows the assignment suggested search space and strictly evaluates on
validation data (never touching test data).
"""

from __future__ import annotations

import itertools
import time
from typing import Any

import numpy as np

from .network import NeuralNetwork

DEFAULT_SEARCH_SPACE: dict[str, list[Any]] = {
    "num_hidden_layers": [1, 2, 3, 4],
    "neurons_per_layer": [16, 32, 64, 128],
    "learning_rate": [0.1, 0.01, 0.001, 0.0001],
    "batch_size": [16, 32, 64, 128],
    "epochs": [50, 100, 200],
    "activation": ["sigmoid", "tanh", "relu", "leaky_relu"],
    "initialization": ["random", "xavier", "he"],
    "optimizer": ["mini_batch_gd", "momentum", "rmsprop", "adam"],
    "momentum_beta": [0.8, 0.9, 0.99],
}


def _build_layer_spec(
    n_input: int,
    n_output: int,
    num_hidden_layers: int,
    neurons_per_layer: int,
    activation: str,
    output_activation: str = "softmax",
) -> tuple[list[int], list[str]]:
    layer_dims = [int(n_input)] + [int(neurons_per_layer)] * int(num_hidden_layers) + [int(n_output)]
    activations = [activation.lower()] * int(num_hidden_layers) + [output_activation.lower()]
    return layer_dims, activations


def random_search(
    X_train: Any,
    y_train: np.ndarray,
    X_val: Any,
    y_val: np.ndarray,
    n_output: int,
    search_space: dict[str, list[Any]] | None = None,
    n_trials: int = 12,
    seed: int = 42,
    output_activation: str = "softmax",
    l1_lambda: float = 0.0,
    l2_lambda: float = 0.0,
    dropout_rate: float = 0.0,
    early_stopping: bool = False,
    patience: int = 10,
    dtype: type | np.dtype = np.float64,
    verbose: bool = False,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Run a seeded random search selecting solely on validation accuracy & loss."""
    space = DEFAULT_SEARCH_SPACE if search_space is None else search_space
    rng = np.random.default_rng(seed)
    n_input = X_train.shape[1]

    trials: list[dict[str, Any]] = []
    best_trial: dict[str, Any] | None = None

    for trial_id in range(1, n_trials + 1):
        cfg = {k: v[int(rng.integers(0, len(v)))] for k, v in space.items()}
        trial_seed = int(seed + trial_id)
        t0 = time.perf_counter()

        record: dict[str, Any] = {
            "trial_id": trial_id,
            "seed": trial_seed,
            **cfg,
            "status": "ok",
            "val_acc": float("nan"),
            "val_loss": float("nan"),
            "train_acc": float("nan"),
            "train_loss": float("nan"),
            "updates": 0,
            "elapsed_sec": 0.0,
            "error": None,
        }

        try:
            layer_dims, activations = _build_layer_spec(
                n_input=n_input,
                n_output=n_output,
                num_hidden_layers=cfg["num_hidden_layers"],
                neurons_per_layer=cfg["neurons_per_layer"],
                activation=cfg["activation"],
                output_activation=output_activation,
            )
            model = NeuralNetwork(
                layer_dims=layer_dims,
                activations=activations,
                initialization=cfg["initialization"],
                optimizer=cfg["optimizer"],
                learning_rate=cfg["learning_rate"],
                beta=cfg.get("momentum_beta", 0.9),
                l1_lambda=l1_lambda,
                l2_lambda=l2_lambda,
                dropout_rate=dropout_rate,
                seed=trial_seed,
                dtype=dtype,
            )
            hist = model.fit(
                X_train,
                y_train,
                X_val=X_val,
                y_val=y_val,
                epochs=cfg["epochs"],
                batch_size=cfg["batch_size"],
                early_stopping=early_stopping,
                patience=patience,
                verbose=False,
            )
            # fit() restores the min_delta checkpoint, which can differ from argmin.
            epoch = model.best_epoch if early_stopping else hist["epoch"][-1]
            if epoch is None:
                raise ValueError("No finite validation checkpoint")
            idx = hist["epoch"].index(epoch)
            record["evaluated_epoch"] = epoch
            if not np.isfinite(hist["val_loss"][idx]) or any(hist["nonfinite_steps"]):
                record["status"] = "diverged"
            record["val_acc"] = float(hist["val_acc"][idx])
            record["val_loss"] = float(hist["val_loss"][idx])
            record["train_acc"] = float(hist["train_acc"][idx])
            record["train_loss"] = float(hist["train_data_loss"][idx])
            record["updates"] = int(model.total_updates)
        except Exception as exc:  # Log unstable/failed configurations cleanly
            record["status"] = "failed"
            record["error"] = str(exc)

        record["elapsed_sec"] = time.perf_counter() - t0
        trials.append(record)

        if record["status"] == "ok":
            if best_trial is None or (
                record["val_acc"] > best_trial["val_acc"]
                or (
                    record["val_acc"] == best_trial["val_acc"]
                    and record["val_loss"] < best_trial["val_loss"]
                )
            ):
                best_trial = record

        if verbose:
            print(
                f"Trial {trial_id:2d}/{n_trials} [{record['status']}] "
                f"val_acc={record['val_acc']:.4f} val_loss={record['val_loss']:.4f} "
                f"cfg={cfg}"
            )

    return best_trial, trials


def grid_search(
    X_train: Any,
    y_train: np.ndarray,
    X_val: Any,
    y_val: np.ndarray,
    n_output: int,
    param_grid: dict[str, list[Any]],
    seed: int = 42,
    output_activation: str = "softmax",
    l1_lambda: float = 0.0,
    l2_lambda: float = 0.0,
    dropout_rate: float = 0.0,
    early_stopping: bool = False,
    patience: int = 10,
    dtype: type | np.dtype = np.float64,
    verbose: bool = False,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Run a systematic grid search (mirroring Lab 7 ParameterGrid) on validation data."""
    keys = list(param_grid.keys())
    combos = list(itertools.product(*(param_grid[k] for k in keys)))
    n_input = X_train.shape[1]

    trials: list[dict[str, Any]] = []
    best_trial: dict[str, Any] | None = None

    for trial_id, values in enumerate(combos, start=1):
        cfg = dict(zip(keys, values))
        t0 = time.perf_counter()
        record: dict[str, Any] = {
            "trial_id": trial_id,
            "seed": seed,
            **cfg,
            "status": "ok",
            "val_acc": float("nan"),
            "val_loss": float("nan"),
            "train_acc": float("nan"),
            "train_loss": float("nan"),
            "updates": 0,
            "elapsed_sec": 0.0,
            "error": None,
        }

        try:
            layer_dims, activations = _build_layer_spec(
                n_input=n_input,
                n_output=n_output,
                num_hidden_layers=cfg["num_hidden_layers"],
                neurons_per_layer=cfg["neurons_per_layer"],
                activation=cfg["activation"],
                output_activation=output_activation,
            )
            model = NeuralNetwork(
                layer_dims=layer_dims,
                activations=activations,
                initialization=cfg["initialization"],
                optimizer=cfg["optimizer"],
                learning_rate=cfg["learning_rate"],
                beta=cfg.get("momentum_beta", 0.9),
                l1_lambda=l1_lambda,
                l2_lambda=l2_lambda,
                dropout_rate=dropout_rate,
                seed=seed,
                dtype=dtype,
            )
            hist = model.fit(
                X_train,
                y_train,
                X_val=X_val,
                y_val=y_val,
                epochs=cfg["epochs"],
                batch_size=cfg["batch_size"],
                early_stopping=early_stopping,
                patience=patience,
                verbose=False,
            )
            # fit() restores the min_delta checkpoint, which can differ from argmin.
            epoch = model.best_epoch if early_stopping else hist["epoch"][-1]
            if epoch is None:
                raise ValueError("No finite validation checkpoint")
            idx = hist["epoch"].index(epoch)
            record["evaluated_epoch"] = epoch
            if not np.isfinite(hist["val_loss"][idx]) or any(hist["nonfinite_steps"]):
                record["status"] = "diverged"
            record["val_acc"] = float(hist["val_acc"][idx])
            record["val_loss"] = float(hist["val_loss"][idx])
            record["train_acc"] = float(hist["train_acc"][idx])
            record["train_loss"] = float(hist["train_data_loss"][idx])
            record["updates"] = int(model.total_updates)
        except Exception as exc:
            record["status"] = "failed"
            record["error"] = str(exc)

        record["elapsed_sec"] = time.perf_counter() - t0
        trials.append(record)

        if record["status"] == "ok":
            if best_trial is None or (
                record["val_acc"] > best_trial["val_acc"]
                or (
                    record["val_acc"] == best_trial["val_acc"]
                    and record["val_loss"] < best_trial["val_loss"]
                )
            ):
                best_trial = record

        if verbose:
            print(
                f"Grid {trial_id:2d}/{len(combos)} [{record['status']}] "
                f"val_acc={record['val_acc']:.4f} val_loss={record['val_loss']:.4f} "
                f"cfg={cfg}"
            )

    return best_trial, trials
