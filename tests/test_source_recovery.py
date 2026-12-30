"""Regression tests for private source restoration and annotation preservation."""

import hashlib
import json
from pathlib import Path

import pandas as pd

from collection.restore_sources import check_file, restore

ROOT = Path(__file__).resolve().parents[1]


def test_source_restore_rejects_wrong_version_and_preserves_existing(tmp_path):
    source = tmp_path / "in"
    source.mkdir()
    original = source / "LID_train.csv"
    dest = tmp_path / "out" / "comi_LID_train.csv"
    data = b'Sentences\r\n"first line\nsecond line"\r\n'
    row = {"source_file": dest.name, "sha256": hashlib.sha256(data).hexdigest(), "input_rows": "1"}
    original.write_bytes(b"wrong version")
    assert restore(row, source, dest) == "rejected wrong source hash"
    assert not dest.exists()

    original.write_bytes(data)
    assert restore(row, source, dest) == "verified"
    assert dest.read_bytes() == data
    assert check_file(dest, dict(row, input_rows="2")).startswith("row count mismatch")
    dest.write_bytes(b"local changes")
    assert check_file(dest, row) == "hash mismatch"
    assert dest.read_bytes() == b"local changes"


def test_cleaning_preserves_annotation_flags():
    # Exercise the actual notebook assignment on a DataFrame where .flags is metadata.
    path = ROOT / "notebooks" / "collection & preprocessing" / "09_cleaning_preprocessing.ipynb"
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    lines = [line for cell in cells if cell["cell_type"] == "code" for line in cell["source"]]
    assignment, = [line for line in lines if line.startswith("work['annotation_flags'] = ")]
    values = ["", "annotator_disagreement", "synthetic_unverified"]
    work = pd.DataFrame({"flags": values})
    exec(assignment, {"work": work})
    assert work["annotation_flags"].tolist() == values
