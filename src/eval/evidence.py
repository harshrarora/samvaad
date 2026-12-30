"""Capture labeled test counts without storing text, IDs or individual predictions."""

import argparse
import json
from pathlib import Path

import numpy as np


def evidence_directory():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", type=Path,
                        help="New private reporting directory. Leave comparison tables and models untouched.")
    out = parser.parse_args().evidence_dir
    if out is not None:
        out.mkdir(parents=True, exist_ok=False)
    return out


def check_order(first, second):
    if (list(first.class_names) != list(second.class_names)
            or not np.array_equal(first.y_test, second.y_test)
            or first.sample_ids_test is None
            or not np.array_equal(first.sample_ids_test, second.sample_ids_test)):
        raise ValueError("Different class order, labels or test IDs across representations")


def save_evidence(folder, task, scope, rows, evaluations, y_test, labels):
    """Bind model metadata to its own evaluation before any CSV sorting."""
    if len(rows) != len(evaluations) or len({r["model"] for r in rows}) != len(rows):
        raise ValueError("Missing evaluation or duplicate model name")
    records = []
    for row, ev in zip(rows, evaluations):
        cm = np.asarray(ev["confusion_matrix"])
        n = len(labels)
        if (list(ev["class_names"]) != list(labels) or cm.shape != (n, n)
                or not np.issubdtype(cm.dtype, np.integer) or np.any(cm < 0)
                or not np.array_equal(cm.sum(axis=1), np.bincount(y_test, minlength=n))
                or not np.isclose(cm.trace() / len(y_test), ev["accuracy"])):
            raise ValueError(f"Invalid matrix for {row['model']}")
        scores = {name: ev[name] for name in ("accuracy", "macro_precision", "macro_recall",
                                               "macro_f1", "weighted_f1", "roc_auc_ovr_macro")}
        records.append(dict(model=row["model"], counts=cm.tolist(), scores=scores,
                            representation=row.get("representation"),
                            train_sec=row.get("train_sec"), inf_sec=row.get("inf_sec")))
    data = dict(task=task, scope=scope, labels=list(labels), records=records)
    path = folder / f"{task}_{scope}_matrices.json"
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
