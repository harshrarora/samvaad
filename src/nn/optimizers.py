"""Scratch optimization algorithms for the pure-NumPy DNN (UCS551 Task 6).

Implements all 6 required update regimes following Deep Learning-V slides:
  1. batch_gd       - One update per epoch over all training samples
  2. sgd            - One update per shuffled sample (batch_size = 1)
  3. mini_batch_gd  - One update per mini-batch (keeps final partial batch)
  4. momentum       - Exponentially weighted moving average of gradients
  5. rmsprop        - Rescaled updates using squared-gradient moving average
  6. adam           - First and second moments with bias correction

Note on Adam: DL-V slide 20 shows raw moments without bias correction; Blueprint
Rev 02 (p. 17) explicitly requires bias correction, which is included here.
"""

from __future__ import annotations

import numpy as np

SUPPORTED_OPTIMIZERS = (
    "batch_gd",
    "sgd",
    "mini_batch_gd",
    "momentum",
    "rmsprop",
    "adam",
)


class Optimizer:
    """Stateful parameter optimizer operating purely on NumPy dicts."""

    def __init__(
        self,
        name: str = "adam",
        learning_rate: float = 0.001,
        beta: float = 0.9,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        key = name.lower()
        if key not in SUPPORTED_OPTIMIZERS:
            raise ValueError(f"Unsupported optimizer '{name}'. Choose from {SUPPORTED_OPTIMIZERS}.")
        self.name = key
        self.learning_rate = float(learning_rate)
        self.beta = float(beta)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)

        self.t: int = 0
        self.VdW: dict[str, np.ndarray] = {}
        self.Vdb: dict[str, np.ndarray] = {}
        self.SdW: dict[str, np.ndarray] = {}
        self.Sdb: dict[str, np.ndarray] = {}

    def _ensure_state(self, parameters: dict[str, np.ndarray], num_layers: int) -> None:
        if self.VdW or self.SdW:
            return
        if self.name in ("momentum", "adam"):
            for l in range(1, num_layers + 1):
                self.VdW[f"W{l}"] = np.zeros_like(parameters[f"W{l}"])
                self.Vdb[f"b{l}"] = np.zeros_like(parameters[f"b{l}"])
        if self.name in ("rmsprop", "adam"):
            for l in range(1, num_layers + 1):
                self.SdW[f"W{l}"] = np.zeros_like(parameters[f"W{l}"])
                self.Sdb[f"b{l}"] = np.zeros_like(parameters[f"b{l}"])

    def reset(self) -> None:
        """Clear accumulated optimizer moments and step counter."""
        self.t = 0
        self.VdW.clear()
        self.Vdb.clear()
        self.SdW.clear()
        self.Sdb.clear()

    def step(
        self,
        parameters: dict[str, np.ndarray],
        grads: dict[str, np.ndarray],
        num_layers: int,
    ) -> dict[str, np.ndarray]:
        """Apply one optimization update step in place and return parameters."""
        self._ensure_state(parameters, num_layers)
        self.t += 1
        lr = self.learning_rate

        for l in range(1, num_layers + 1):
            Wk = f"W{l}"
            bk = f"b{l}"
            dW = grads[f"dW{l}"]
            db = grads[f"db{l}"]
            dtype = parameters[Wk].dtype
            lr_t = dtype.type(lr)
            eps_t = dtype.type(self.eps)

            if self.name in ("batch_gd", "sgd", "mini_batch_gd"):
                parameters[Wk] = parameters[Wk] - lr_t * dW
                parameters[bk] = parameters[bk] - lr_t * db

            elif self.name == "momentum":
                b = dtype.type(self.beta)
                one_minus_b = dtype.type(1.0 - self.beta)
                self.VdW[Wk] = b * self.VdW[Wk] + one_minus_b * dW
                self.Vdb[bk] = b * self.Vdb[bk] + one_minus_b * db
                parameters[Wk] = parameters[Wk] - lr_t * self.VdW[Wk]
                parameters[bk] = parameters[bk] - lr_t * self.Vdb[bk]

            elif self.name == "rmsprop":
                b = dtype.type(self.beta)
                one_minus_b = dtype.type(1.0 - self.beta)
                self.SdW[Wk] = b * self.SdW[Wk] + one_minus_b * (dW * dW)
                self.Sdb[bk] = b * self.Sdb[bk] + one_minus_b * (db * db)
                parameters[Wk] = parameters[Wk] - lr_t * dW / np.sqrt(self.SdW[Wk] + eps_t)
                parameters[bk] = parameters[bk] - lr_t * db / np.sqrt(self.Sdb[bk] + eps_t)

            elif self.name == "adam":
                b1 = dtype.type(self.beta1)
                b2 = dtype.type(self.beta2)
                one_minus_b1 = dtype.type(1.0 - self.beta1)
                one_minus_b2 = dtype.type(1.0 - self.beta2)
                self.VdW[Wk] = b1 * self.VdW[Wk] + one_minus_b1 * dW
                self.Vdb[bk] = b1 * self.Vdb[bk] + one_minus_b1 * db
                self.SdW[Wk] = b2 * self.SdW[Wk] + one_minus_b2 * (dW * dW)
                self.Sdb[bk] = b2 * self.Sdb[bk] + one_minus_b2 * (db * db)

                corr1 = dtype.type(1.0 - self.beta1 ** self.t)
                corr2 = dtype.type(1.0 - self.beta2 ** self.t)
                VdW_corr = self.VdW[Wk] / corr1
                Vdb_corr = self.Vdb[bk] / corr1
                SdW_corr = self.SdW[Wk] / corr2
                Sdb_corr = self.Sdb[bk] / corr2

                parameters[Wk] = parameters[Wk] - lr_t * VdW_corr / (np.sqrt(SdW_corr) + eps_t)
                parameters[bk] = parameters[bk] - lr_t * Vdb_corr / (np.sqrt(Sdb_corr) + eps_t)

        return parameters

    def get_config(self) -> dict[str, object]:
        """Serialize optimizer configuration for metadata logs."""
        return {
            "name": self.name,
            "learning_rate": self.learning_rate,
            "beta": self.beta,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "eps": self.eps,
        }


def resolve_batch_size(optimizer_name: str, batch_size: int | None, n_samples: int) -> int:
    """Resolve effective batch size for the chosen optimization regime."""
    key = optimizer_name.lower()
    if key == "batch_gd":
        return n_samples
    if key == "sgd":
        return 1
    if batch_size is None:
        return min(32, n_samples)
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")
    return min(int(batch_size), n_samples)
