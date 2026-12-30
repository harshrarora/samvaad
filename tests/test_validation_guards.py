import numpy as np
import pytest

from src.nn import MultiTaskDNN, NeuralNetwork, one_hot_encode, sigmoid
from src.nn.losses import binary_cross_entropy


def test_float32_perfect_probabilities_and_integer_sigmoid():
    p = np.array([[1, 0]], dtype=np.float32)
    assert 0 <= binary_cross_entropy(p, p) < 1e-8
    assert sigmoid(np.array([0]))[0] == 0.5
    with pytest.raises(ValueError):
        one_hot_encode([0.5, 1], 2)


def test_network_rejects_broadcast_targets_and_invalid_batches():
    X, y = np.ones((3, 2)), np.array([0, 1, 0])
    model = NeuralNetwork([2, 2], ["softmax"])
    for target in (y[:1], y[:0], np.ones((3, 2))):
        with pytest.raises(ValueError):
            model.fit(X, y, X, target, epochs=1)
    with pytest.raises(ValueError):
        model.fit(X, y[:2], epochs=1)
    with pytest.raises(ValueError):
        model.predict_proba(X, batch_size=-1)
    assert model.total_updates == 0


def test_joint_network_checks_both_heads():
    X, y = np.ones((3, 2)), np.array([0, 1, 0])
    model = MultiTaskDNN([2, 3], n_lang=2, n_dept=2)
    with pytest.raises(ValueError):
        model.fit(X, y, y, X_val=X, y_lang_val=y)
    with pytest.raises(ValueError):
        model.fit(X, y, y, X_val=X, y_lang_val=y, y_dept_val=y[:1])
    with pytest.raises(ValueError):
        model.predict_proba(X, batch_size=-1)


def test_nonfinite_batch_cannot_report_success():
    X, y = np.full((3, 2), np.nan), np.array([0, 1, 0])
    single = NeuralNetwork([2, 2], ["softmax"])
    joint = MultiTaskDNN([2, 3], n_lang=2, n_dept=2)
    with pytest.raises(FloatingPointError):
        single.fit(X, y, epochs=1)
    with pytest.raises(FloatingPointError):
        joint.fit(X, y, y, epochs=1)
    assert single.total_updates == joint.total_updates == 0
