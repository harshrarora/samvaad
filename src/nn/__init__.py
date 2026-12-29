"""Pure-NumPy Deep Neural Network & optimization module for SAMVAAD (UCS551 Tasks 5-8)."""

from .activations import (
    ACTIVATIONS,
    apply_activation,
    apply_activation_backward,
    leaky_relu,
    log_softmax,
    relu,
    sigmoid,
    softmax,
    tanh,
)
from .initializers import SUPPORTED_INITIALIZERS, copy_parameters, initialize_parameters
from .losses import (
    binary_cross_entropy,
    binary_cross_entropy_from_logits,
    categorical_cross_entropy,
    categorical_cross_entropy_from_logits,
    one_hot_encode,
    regularization_penalty,
)
from .multitask import MultiTaskDNN
from .network import NeuralNetwork
from .optimizers import Optimizer, SUPPORTED_OPTIMIZERS, resolve_batch_size
from .tuning import DEFAULT_SEARCH_SPACE, grid_search, random_search

__all__ = [
    "ACTIVATIONS",
    "DEFAULT_SEARCH_SPACE",
    "MultiTaskDNN",
    "NeuralNetwork",
    "Optimizer",
    "SUPPORTED_INITIALIZERS",
    "SUPPORTED_OPTIMIZERS",
    "apply_activation",
    "apply_activation_backward",
    "binary_cross_entropy",
    "binary_cross_entropy_from_logits",
    "categorical_cross_entropy",
    "categorical_cross_entropy_from_logits",
    "copy_parameters",
    "grid_search",
    "initialize_parameters",
    "leaky_relu",
    "log_softmax",
    "one_hot_encode",
    "random_search",
    "regularization_penalty",
    "relu",
    "resolve_batch_size",
    "sigmoid",
    "softmax",
    "tanh",
]
