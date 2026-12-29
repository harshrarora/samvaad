"""Loss functions and L1/L2 regularization penalties for the pure-NumPy DNN.

Follows UCS551 Deep Learning-I, IV, and VI conventions:
  - Column-major shapes: logits/probs/targets have shape (n_outputs, m).
  - L2 penalty: (lambda / (2 * m)) * sum(||W_l||_F^2)  [DL-VI slide 5, Lab 7].
  - L1 penalty: (lambda / m) * sum(|W_l|)
"""

from __future__ import annotations

import numpy as np

from .activations import log_softmax


def binary_cross_entropy_from_logits(Z: np.ndarray, Y: np.ndarray) -> float:
    """Numerically stable mean BCE directly from output logits Z.

    Uses: max(Z, 0) - Z * Y + log(1 + exp(-|Z|)), avoiding log(0) and overflow.
    """
    m = Y.shape[1]
    loss_matrix = np.maximum(Z, 0.0) - Z * Y + np.log1p(np.exp(-np.abs(Z)))
    return float(np.sum(loss_matrix) / m)


def binary_cross_entropy(P: np.ndarray, Y: np.ndarray, eps: float = 1e-12) -> float:
    """Mean Binary Cross-Entropy from probabilities P in [0, 1]."""
    m = Y.shape[1]
    P_clip = np.clip(P, eps, 1.0 - eps)
    return float(-np.sum(Y * np.log(P_clip) + (1.0 - Y) * np.log(1.0 - P_clip)) / m)


def categorical_cross_entropy_from_logits(Z: np.ndarray, Y_onehot: np.ndarray) -> float:
    """Numerically stable mean CCE directly from logits Z using shifted log-softmax."""
    m = Y_onehot.shape[1]
    log_probs = log_softmax(Z, axis=0)
    return float(-np.sum(Y_onehot * log_probs) / m)


def categorical_cross_entropy(P: np.ndarray, Y_onehot: np.ndarray, eps: float = 1e-12) -> float:
    """Mean Categorical Cross-Entropy from probabilities P."""
    m = Y_onehot.shape[1]
    P_clip = np.clip(P, eps, 1.0)
    return float(-np.sum(Y_onehot * np.log(P_clip)) / m)


def regularization_penalty(
    parameters: dict[str, np.ndarray],
    num_layers: int,
    m: int,
    l1_lambda: float = 0.0,
    l2_lambda: float = 0.0,
) -> float:
    """Compute L1 and/or L2 weight penalty matching DL-VI slide 5."""
    penalty = 0.0
    if l2_lambda > 0.0:
        sq_sum = 0.0
        for l in range(1, num_layers + 1):
            W = parameters[f"W{l}"]
            sq_sum += float(np.sum(W * W))
        penalty += (l2_lambda / (2.0 * m)) * sq_sum
    if l1_lambda > 0.0:
        abs_sum = 0.0
        for l in range(1, num_layers + 1):
            W = parameters[f"W{l}"]
            abs_sum += float(np.sum(np.abs(W)))
        penalty += (l1_lambda / m) * abs_sum
    return penalty


def one_hot_encode(y: np.ndarray, num_classes: int, dtype: np.dtype = np.float64) -> np.ndarray:
    """Convert 1D integer class indices (m,) to column-major one-hot (C, m)."""
    y_int = np.asarray(y, dtype=np.int64).ravel()
    if y_int.size > 0 and (np.min(y_int) < 0 or np.max(y_int) >= num_classes):
        raise ValueError(f"Class indices must be in [0, {num_classes - 1}].")
    Y = np.zeros((num_classes, y_int.size), dtype=dtype)
    Y[y_int, np.arange(y_int.size)] = 1.0
    return Y
