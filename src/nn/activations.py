"""Activation functions and derivatives for the pure-NumPy DNN.

Follows UCS551 Deep Learning-IV notation (column-major activations: (n_l, m)).
Only NumPy is imported.
"""

from __future__ import annotations

import numpy as np

LEAKY_RELU_ALPHA = 0.01


def sigmoid(Z: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid activation: 1 / (1 + exp(-Z))."""
    Z_arr = np.asarray(Z)
    if not np.issubdtype(Z_arr.dtype, np.floating):
        Z_arr = Z_arr.astype(np.float64)
    out = np.empty_like(Z_arr, dtype=Z_arr.dtype)
    pos = Z_arr >= 0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-Z_arr[pos]))
    exp_neg = np.exp(Z_arr[neg])
    out[neg] = exp_neg / (1.0 + exp_neg)
    return out


def sigmoid_backward(dA: np.ndarray, Z: np.ndarray, A: np.ndarray | None = None) -> np.ndarray:
    """dZ = dA * sigmoid(Z) * (1 - sigmoid(Z))."""
    S = sigmoid(Z) if A is None else A
    return dA * S * (1.0 - S)


def tanh(Z: np.ndarray) -> np.ndarray:
    """Hyperbolic tangent activation: (e^Z - e^-Z) / (e^Z + e^-Z)."""
    return np.tanh(Z)


def tanh_backward(dA: np.ndarray, Z: np.ndarray, A: np.ndarray | None = None) -> np.ndarray:
    """dZ = dA * (1 - tanh(Z)^2)."""
    T = np.tanh(Z) if A is None else A
    return dA * (1.0 - T * T)


def relu(Z: np.ndarray) -> np.ndarray:
    """Rectified Linear Unit activation: max(0, Z)."""
    return np.maximum(0.0, Z).astype(Z.dtype, copy=False)


def relu_backward(dA: np.ndarray, Z: np.ndarray, A: np.ndarray | None = None) -> np.ndarray:
    """dZ = dA where Z > 0, else 0 (convention: 0 at Z == 0)."""
    dZ = np.array(dA, copy=True)
    dZ[Z <= 0] = 0.0
    return dZ


def leaky_relu(Z: np.ndarray, alpha: float = LEAKY_RELU_ALPHA) -> np.ndarray:
    """Leaky ReLU activation: Z if Z > 0 else alpha * Z."""
    slope = Z.dtype.type(alpha) if np.issubdtype(Z.dtype, np.floating) else alpha
    return np.where(Z > 0, Z, slope * Z)


def leaky_relu_backward(
    dA: np.ndarray,
    Z: np.ndarray,
    A: np.ndarray | None = None,
    alpha: float = LEAKY_RELU_ALPHA,
) -> np.ndarray:
    """dZ = dA where Z > 0, else alpha * dA."""
    slope = Z.dtype.type(alpha) if np.issubdtype(Z.dtype, np.floating) else alpha
    return np.where(Z > 0, dA, slope * dA)


def log_softmax(Z: np.ndarray, axis: int = 0) -> np.ndarray:
    """Numerically stable log-softmax using max-logit shifting along class axis."""
    Z_max = np.max(Z, axis=axis, keepdims=True)
    Z_shift = Z - Z_max
    log_sum_exp = np.log(np.sum(np.exp(Z_shift), axis=axis, keepdims=True))
    return Z_shift - log_sum_exp


def softmax(Z: np.ndarray, axis: int = 0) -> np.ndarray:
    """Numerically stable softmax along class axis (default axis=0 for (C, m))."""
    return np.exp(log_softmax(Z, axis=axis))


def linear(Z: np.ndarray) -> np.ndarray:
    """Identity activation."""
    return Z


def linear_backward(dA: np.ndarray, Z: np.ndarray, A: np.ndarray | None = None) -> np.ndarray:
    """Derivative of identity activation."""
    return dA


ACTIVATIONS = {
    "sigmoid": (sigmoid, sigmoid_backward),
    "tanh": (tanh, tanh_backward),
    "relu": (relu, relu_backward),
    "leaky_relu": (leaky_relu, leaky_relu_backward),
    "softmax": (softmax, None),  # Paired with CCE -> dZ_L = A_L - Y
    "linear": (linear, linear_backward),
}


def apply_activation(name: str, Z: np.ndarray) -> np.ndarray:
    """Apply a named activation function."""
    key = name.lower()
    if key not in ACTIVATIONS:
        raise ValueError(f"Unsupported activation '{name}'. Choose from {list(ACTIVATIONS)}.")
    fn, _ = ACTIVATIONS[key]
    return fn(Z)


def apply_activation_backward(
    name: str,
    dA: np.ndarray,
    Z: np.ndarray,
    A: np.ndarray | None = None,
) -> np.ndarray:
    """Compute dZ = dA * g'(Z) for a named hidden/output activation."""
    key = name.lower()
    if key not in ACTIVATIONS:
        raise ValueError(f"Unsupported activation '{name}'. Choose from {list(ACTIVATIONS)}.")
    _, bwd = ACTIVATIONS[key]
    if bwd is None:
        raise ValueError("Softmax backward must use the fused Softmax+CCE output gradient (A_L - Y).")
    return bwd(dA, Z, A)
