"""Data-loading contract and leakage checks for SAMVAAD prepared datasets.

Supports dropping in finalized train/val/test matrices produced by Tasks 1-3:
  - Feature matrices: X_{split}.npz (scipy sparse) or X_{split}.npy (dense numpy)
  - Targets: y_{task}_{split}.npy  (task = 'lang' or 'dept')
  - Optional IDs: sample_ids_{split}.npy, group_ids_{split}.npy
  - Label map: label_map.json  ({"lang": [...], "dept": [...]})

Raises ValueError immediately if any sample_id or group_id overlaps across splits.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

DEFAULT_LANG_NAMES = [
    "English",
    "Hindi",
    "Romanized_Hindi",
    "Hinglish",
    "Punjabi",
    "Romanized_Punjabi",
    "Punjabi_English",
]

DEFAULT_DEPT_NAMES = [
    "Academics",
    "Examination",
    "Placement",
    "Finance",
    "Hostel_Maintenance",
    "Mess_Food",
    "IT_Services",
    "Library",
]


@dataclass
class DatasetBundle:
    """Container holding aligned train/val/test matrices, targets, and metadata."""

    task: str
    X_train: Any
    y_train: np.ndarray
    X_val: Any
    y_val: np.ndarray
    X_test: Any
    y_test: np.ndarray
    class_names: list[str]
    groups_train: np.ndarray | None = None
    groups_val: np.ndarray | None = None
    groups_test: np.ndarray | None = None
    sample_ids_train: np.ndarray | None = None
    sample_ids_val: np.ndarray | None = None
    sample_ids_test: np.ndarray | None = None
    feature_mode: str = "continuous"
    is_fixture: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


def check_split_leakage(
    ids_train: np.ndarray | None,
    ids_val: np.ndarray | None,
    ids_test: np.ndarray | None,
    label: str = "sample_id",
) -> None:
    """Raise ValueError if any identifier appears in more than one split."""
    splits: list[tuple[str, set[str]]] = []
    for name, arr in (("train", ids_train), ("val", ids_val), ("test", ids_test)):
        if arr is not None:
            splits.append((name, {str(v) for v in np.asarray(arr).ravel()}))

    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            n1, s1 = splits[i]
            n2, s2 = splits[j]
            overlap = s1 & s2
            if overlap:
                sample = sorted(overlap)[:5]
                raise ValueError(
                    f"Data leakage detected for {label} between '{n1}' and '{n2}': "
                    f"{len(overlap)} overlapping IDs (examples: {sample})."
                )


def _load_matrix(data_dir: Path, split: str, prefix: str = "X") -> Any:
    npz_path = data_dir / f"{prefix}_{split}.npz"
    npy_path = data_dir / f"{prefix}_{split}.npy"
    if npz_path.exists():
        return sparse.load_npz(npz_path)
    if npy_path.exists():
        return np.load(npy_path, allow_pickle=False)
    raise FileNotFoundError(
        f"Missing feature matrix for split '{split}'. Expected {npz_path.name} or {npy_path.name} in {data_dir}."
    )


def _load_optional_array(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=True)
    return None


def _detect_feature_mode(X: Any) -> str:
    if sparse.issparse(X):
        min_val = float(X.data.min()) if X.data.size > 0 else 0.0
    else:
        arr = np.asarray(X)
        min_val = float(np.min(arr)) if arr.size > 0 else 0.0
    return "non_negative" if min_val >= 0.0 else "continuous"


def load_prepared_bundle(
    data_dir: str | Path,
    task: str = "dept",
    matrix_prefix: str = "X",
    strict_groups: bool = True,
) -> DatasetBundle:
    """Load prepared splits from disk and run strict leakage checks."""
    if task not in ("lang", "dept"):
        raise ValueError("task must be 'lang' or 'dept'.")

    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Prepared data directory not found: {root}")

    label_map_path = root / "label_map.json"
    if not label_map_path.exists():
        raise FileNotFoundError(f"Missing label_map.json in {root}.")
    label_map = json.loads(label_map_path.read_text(encoding="utf-8"))
    if task not in label_map:
        raise KeyError(f"Key '{task}' not found in {label_map_path}.")
    class_names = [str(c) for c in label_map[task]]

    X_train = _load_matrix(root, "train", prefix=matrix_prefix)
    X_val = _load_matrix(root, "val", prefix=matrix_prefix)
    X_test = _load_matrix(root, "test", prefix=matrix_prefix)

    y_train = np.load(root / f"y_{task}_train.npy", allow_pickle=False)
    y_val = np.load(root / f"y_{task}_val.npy", allow_pickle=False)
    y_test = np.load(root / f"y_{task}_test.npy", allow_pickle=False)

    if X_train.shape[0] != y_train.shape[0] or X_val.shape[0] != y_val.shape[0] or X_test.shape[0] != y_test.shape[0]:
        raise ValueError("Feature matrix row count does not match target array length.")

    n_classes = len(class_names)
    for split_name, y_arr in (("train", y_train), ("val", y_val), ("test", y_test)):
        if y_arr.size > 0 and (int(np.min(y_arr)) < 0 or int(np.max(y_arr)) >= n_classes):
            raise ValueError(
                f"Target values in y_{task}_{split_name} must lie in [0, {n_classes - 1}]."
            )

    sid_tr = _load_optional_array(root / "sample_ids_train.npy")
    sid_va = _load_optional_array(root / "sample_ids_val.npy")
    sid_te = _load_optional_array(root / "sample_ids_test.npy")
    gid_tr = _load_optional_array(root / "group_ids_train.npy")
    gid_va = _load_optional_array(root / "group_ids_val.npy")
    gid_te = _load_optional_array(root / "group_ids_test.npy")

    check_split_leakage(sid_tr, sid_va, sid_te, label="sample_id")
    if strict_groups and (gid_tr is None or gid_va is None or gid_te is None):
        raise ValueError("Missing group_ids_{train,val,test}.npy (required when strict_groups=True).")
    check_split_leakage(gid_tr, gid_va, gid_te, label="group_id")

    return DatasetBundle(
        task=task,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        class_names=class_names,
        groups_train=gid_tr,
        groups_val=gid_va,
        groups_test=gid_te,
        sample_ids_train=sid_tr,
        sample_ids_val=sid_va,
        sample_ids_test=sid_te,
        feature_mode=_detect_feature_mode(X_train),
        is_fixture=False,
        metadata={"data_dir": str(root), "matrix_prefix": matrix_prefix},
    )


def save_prepared_bundle(bundle: DatasetBundle, out_dir: str | Path) -> Path:
    """Save a DatasetBundle in the standard Tasks 1-3 handover format."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    for split, X in (("train", bundle.X_train), ("val", bundle.X_val), ("test", bundle.X_test)):
        if sparse.issparse(X):
            sparse.save_npz(root / f"X_{split}.npz", X)
        else:
            np.save(root / f"X_{split}.npy", np.asarray(X))

    np.save(root / f"y_{bundle.task}_train.npy", np.asarray(bundle.y_train))
    np.save(root / f"y_{bundle.task}_val.npy", np.asarray(bundle.y_val))
    np.save(root / f"y_{bundle.task}_test.npy", np.asarray(bundle.y_test))

    for prefix, arrays in (
        ("sample_ids", (bundle.sample_ids_train, bundle.sample_ids_val, bundle.sample_ids_test)),
        ("group_ids", (bundle.groups_train, bundle.groups_val, bundle.groups_test)),
    ):
        for split, arr in zip(("train", "val", "test"), arrays):
            if arr is not None:
                np.save(root / f"{prefix}_{split}.npy", np.asarray(arr))

    label_map_path = root / "label_map.json"
    existing = json.loads(label_map_path.read_text(encoding="utf-8")) if label_map_path.exists() else {}
    existing[bundle.task] = bundle.class_names
    label_map_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return root


def make_synthetic_bundle(
    task: str = "dept",
    n_features: int = 32,
    n_per_class_train: int = 24,
    n_per_class_val: int = 8,
    n_per_class_test: int = 8,
    feature_mode: str = "non_negative",
    seed: int = 42,
) -> DatasetBundle:
    """Create a small synthetic bundle ONLY for dry-running code before real data arrives."""
    if task not in ("lang", "dept"):
        raise ValueError("task must be 'lang' or 'dept'.")
    class_names = list(DEFAULT_LANG_NAMES if task == "lang" else DEFAULT_DEPT_NAMES)
    n_classes = len(class_names)
    rng = np.random.default_rng(seed)

    if feature_mode == "non_negative":
        templates = rng.uniform(0.0, 0.2, size=(n_classes, n_features))
        cols_per = max(1, n_features // n_classes)
        for c in range(n_classes):
            start = (c * cols_per) % n_features
            templates[c, start : min(start + cols_per, n_features)] += 1.5
    else:
        templates = rng.normal(0.0, 2.2, size=(n_classes, n_features))

    def _gen(n_per_class: int, split: str):
        X_list, y_list, sids, gids = [], [], [], []
        for c in range(n_classes):
            for i in range(n_per_class):
                if feature_mode == "non_negative":
                    x = np.maximum(0.0, templates[c] + rng.normal(0.0, 0.45, size=n_features))
                else:
                    x = templates[c] + rng.normal(0.0, 0.9, size=n_features)
                X_list.append(x)
                y_list.append(c)
                sids.append(f"{split}_{c}_{i}")
                gids.append(f"{split}_grp_{c}_{i // 2}")
        X_mat = np.vstack(X_list)
        if feature_mode == "non_negative":
            X_mat = sparse.csr_matrix(X_mat)
        return X_mat, np.array(y_list, dtype=np.int64), np.array(sids), np.array(gids)

    X_tr, y_tr, s_tr, g_tr = _gen(n_per_class_train, "train")
    X_va, y_va, s_va, g_va = _gen(n_per_class_val, "val")
    X_te, y_te, s_te, g_te = _gen(n_per_class_test, "test")

    return DatasetBundle(
        task=task,
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_va,
        y_val=y_va,
        X_test=X_te,
        y_test=y_te,
        class_names=class_names,
        groups_train=g_tr,
        groups_val=g_va,
        groups_test=g_te,
        sample_ids_train=s_tr,
        sample_ids_val=s_va,
        sample_ids_test=s_te,
        feature_mode=feature_mode,
        is_fixture=True,
        metadata={"warning": "Synthetic dry-run fixture only. Do NOT report as project results."},
    )
