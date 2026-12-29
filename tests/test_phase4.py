"""Smoke tests for Phase 4: data loader contract, leakage checks, notebooks, and demo."""

from __future__ import annotations

import json
import py_compile
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_loader import (
    check_split_leakage,
    load_prepared_bundle,
    make_synthetic_bundle,
    save_prepared_bundle,
)


def test_leakage_checker_catches_overlap():
    check_split_leakage(np.array(["a", "b"]), np.array(["c"]), np.array(["d"]), label="sample_id")
    with pytest.raises(ValueError, match="Data leakage"):
        check_split_leakage(np.array(["g1", "g2"]), np.array(["g2", "g3"]), np.array(["g4"]), label="group_id")


def test_bundle_roundtrip_sparse_and_dense(tmp_path: Path):
    for mode in ("non_negative", "continuous"):
        bundle = make_synthetic_bundle(
            task="dept",
            n_features=12,
            n_per_class_train=4,
            n_per_class_val=2,
            n_per_class_test=2,
            feature_mode=mode,
            seed=9,
        )
        assert bundle.is_fixture is True
        out_dir = tmp_path / mode
        save_prepared_bundle(bundle, out_dir)
        reloaded = load_prepared_bundle(out_dir, task="dept", strict_groups=True)
        assert reloaded.is_fixture is False
        assert reloaded.feature_mode == mode
        assert reloaded.class_names == bundle.class_names
        assert reloaded.X_train.shape == bundle.X_train.shape
        assert np.array_equal(reloaded.y_test, bundle.y_test)


def test_load_rejects_leaked_group_ids_on_disk(tmp_path: Path):
    bundle = make_synthetic_bundle(task="lang", n_features=8, n_per_class_train=3, n_per_class_val=2, n_per_class_test=2)
    # Cast to object so longer 'train_grp_...' string is not truncated to val's <U11 width
    g_val = bundle.groups_val.astype(object)
    g_val[0] = str(bundle.groups_train[0])
    bundle.groups_val = g_val
    out_dir = tmp_path / "leaked"
    save_prepared_bundle(bundle, out_dir)
    with pytest.raises(ValueError, match="group_id"):
        load_prepared_bundle(out_dir, task="lang", strict_groups=True)


def test_notebooks_valid_nbformat_json():
    for nb_name in ("02_ml_baselines.ipynb", "03_dnn_scratch.ipynb"):
        path = REPO_ROOT / "notebooks" / nb_name
        assert path.exists(), f"Missing notebook: {path}"
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["nbformat"] == 4
        assert len(data["cells"]) >= 5
        code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
        assert len(code_cells) >= 4


def test_demo_app_compiles_cleanly():
    demo_path = REPO_ROOT / "app" / "demo.py"
    assert demo_path.exists()
    py_compile.compile(str(demo_path), doraise=True)
