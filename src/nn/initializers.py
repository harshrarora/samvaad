"""Weight initialization methods for the pure-NumPy DNN.

Matches UCS551 Task 5, Deep Learning-II slide 10, and Lab NeuralN.ipynb:
  - random: N(0, 1) * 0.01, b = 0
  - xavier: N(0, 1 / n_{l-1}), b = 0
  - he:     N(0, 2 / n_{l-1}), b = 0
"""

from __future__ import annotations

import numpy as np

SUPPORTED_INITIALIZERS = ("random", "xavier", "he")


def initialize_parameters(
    layer_dims: list[int] | tuple[int, ...],
    method: str = "he",
    seed: int = 42,
    dtype: type | np.dtype = np.float64,
) -> dict[str, np.ndarray]:
    """Initialize weight matrices W_l: (n_l, n_{l-1}) and bias vectors b_l: (n_l, 1)."""
    if len(layer_dims) < 2:
        raise ValueError("layer_dims must contain at least input and output dimensions.")
    key = method.lower()
    if key not in SUPPORTED_INITIALIZERS:
        raise ValueError(f"Unsupported initialization '{method}'. Choose from {SUPPORTED_INITIALIZERS}.")

    np_dtype = np.dtype(dtype)
    rng = np.random.default_rng(seed)
    parameters: dict[str, np.ndarray] = {}

    for l in range(1, len(layer_dims)):
        n_out = int(layer_dims[l])
        n_in = int(layer_dims[l - 1])
        if key == "random":
            scale = 0.01
        elif key == "xavier":
            scale = np.sqrt(1.0 / n_in)
        else:  # "he"
            scale = np.sqrt(2.0 / n_in)

        W = rng.standard_normal((n_out, n_in)) * scale
        b = np.zeros((n_out, 1), dtype=np_dtype)
        parameters[f"W{l}"] = W.astype(np_dtype)
        parameters[f"b{l}"] = b

    return parameters


def copy_parameters(parameters: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Return a deep copy of a parameter dictionary for controlled comparisons."""
    return {k: v.copy() for k, v in parameters.items()}
