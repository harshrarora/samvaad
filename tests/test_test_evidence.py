"""Regression checks for confusion counts, class order and checkpoint reporting."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.build_test_appendix import check_matrix, metrics
from src.eval.evidence import check_order, save_evidence
from src.eval.metrics import evaluate_predictions
from src.eval.plots import plot_regularization


def test_recompute_including_missing_prediction_class(tmp_path):
    labels = ["A", "B", "C"]
    truth = np.array([0, 0, 0, 1, 1, 2])
    ev = evaluate_predictions(truth, np.array([0, 1, 0, 0, 1, 1]), class_names=labels)
    cm = ev["confusion_matrix"]
    check_matrix(cm, np.array([3, 2, 1]))
    for name, value in metrics(cm).items():
        assert value == pytest.approx(ev[name])
    save_evidence(tmp_path, "toy", "fixture", [{"model": "stub"}], [ev], truth, labels)
    saved = json.loads((tmp_path / "toy_fixture_matrices.json").read_text())
    assert saved["records"][0]["counts"] == [[2, 1, 0], [1, 1, 0], [0, 1, 0]]
    with pytest.raises(ValueError):
        save_evidence(tmp_path, "toy", "fixture", [{"model": "stub"}], [ev], truth, labels[::-1])
    for bad in (cm.T, cm.astype(float), np.array([[4, -1, 0], [1, 1, 0], [0, 1, 0]])):
        with pytest.raises(ValueError):
            check_matrix(bad, np.array([3, 2, 1]))


def test_reject_same_labels_with_shuffled_test_ids():
    data = dict(class_names=["A", "B"], y_test=np.array([0, 0, 1]))
    first = SimpleNamespace(**data, sample_ids_test=["x", "y", "z"])
    other = SimpleNamespace(**data, sample_ids_test=["y", "x", "z"])
    check_order(first, first)
    with pytest.raises(ValueError):
        check_order(first, other)


def test_graph_rejects_last_epoch_for_restored_weights():
    row = dict(setting="L2_0.001_plus_early_stopping", best_epoch=8, evaluated_epoch=14,
               epochs_run=14, train_acc=.95, val_acc=.92, val_loss=.2, val_macro_f1=.9)
    with pytest.raises(ValueError, match="evaluated epoch"):
        plot_regularization([row], "language")
