import csv

import pytest

from collection.verify_replay import ARTIFACT, compare


def test_allow_only_annotation_repair_and_verify_segment_parent(tmp_path):
    original, replay = tmp_path / "old.csv", tmp_path / "new.csv"
    flags = {"article": "requires_review"}

    def write(path, flag, partition="train"):
        with path.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sample_id", "parent_sample_id", "flags", "annotation_flags", "partition"])
            writer.writerow(["segment", "article", flag, flag, partition])

    write(original, ARTIFACT)
    write(replay, flags["article"])
    assert compare(original, replay, flags)["corrected_rows"] == 1
    write(replay, flags["article"], "test")
    with pytest.raises(ValueError, match="partition"):
        compare(original, replay, flags)
    write(replay, "unrelated")
    with pytest.raises(ValueError, match="Unexpected annotation"):
        compare(original, replay, flags)
