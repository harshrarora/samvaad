import csv

import pytest

from collection.prepare_review import MARKER, RAW_COLUMNS, mask_source, transform
from collection.verify_synthetic import check_retention


def write_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_withhold_both_sentence_and_split_annotations(tmp_path):
    source = tmp_path / "comi.csv"
    dest = tmp_path / "masked.csv"
    row = dict.fromkeys(RAW_COLUMNS, "['name', '@', 'example', '.', 'invalid']")
    row["Sentences"] = "first line\nname@example.invalid"
    clean = dict.fromkeys(RAW_COLUMNS, "unchanged")
    write_rows(source, [clean, row])
    result = transform(source, dest, {1}, raw=True)
    assert result["rows"] == 2 and result["withheld"] == [1]
    with dest.open(encoding="utf-8-sig", newline="") as stream:
        assert list(csv.DictReader(stream)) == [clean, {**dict.fromkeys(RAW_COLUMNS, "[]"), "Sentences": MARKER}]
    assert "name@example.invalid" in source.read_text(encoding="utf-8-sig")
    with pytest.raises(FileExistsError):
        transform(source, dest, {1}, raw=True)
    with pytest.raises(ValueError, match="schema"):
        mask_source(dict(row, unknown="additional copy"))


def test_mask_all_derived_forms_and_stop_on_unexpected_hits(tmp_path):
    source = tmp_path / "language_nlp.csv"
    dest = tmp_path / "masked.csv"
    row = dict(sample_id="fixture", partition="train", raw_text="99999 99999",
               normalized_text="normalized", text_universal="universal", language_id="3")
    write_rows(source, [row])
    transform(source, dest, {"fixture"}, raw=False)
    with dest.open(encoding="utf-8-sig", newline="") as stream:
        masked = next(csv.DictReader(stream))
    assert masked == dict(row, raw_text=MARKER, normalized_text=MARKER, text_universal=MARKER)
    with pytest.raises(ValueError, match="candidates changed"):
        transform(source, tmp_path / "unexpected.csv", set(), raw=False)


def test_lineage_rejects_changed_labels_and_unearned_review():
    original = dict(sample_id="a", raw_text="fixture", language_label="Punjabi-English")
    row = dict(original, source_row="0", original_sample_id="a", human_verified="False",
               is_synthetic="True", eligible_for_training="False", eligible_for_provisional_modeling="True",
               annotation_status="automated_candidate", partition="train")
    assert check_retention([original], [row], {0}, "language") == {"train": 1}
    for change in (dict(language_label="English"), dict(human_verified="True"), dict(raw_text="changed")):
        with pytest.raises(ValueError):
            check_retention([original], [dict(row, **change)], {0}, "language")
    with pytest.raises(ValueError):
        check_retention([original], [row, row], {0}, "language")


def test_links_and_handles_in_held_out_text_and_paired_scripts(tmp_path):
    source = tmp_path / "language_nlp.csv"
    rows = [dict(sample_id=str(i), partition="test", raw_text=value,
                 normalized_text="copy", text_universal="copy")
            for i, value in enumerate(["@42", "https://example.invalid", "ok"])]
    write_rows(source, rows)
    target = tmp_path / "masked.csv"
    assert transform(source, target, set(), raw=False)["withheld"] == ["0", "1"]
    with target.open(encoding="utf-8-sig", newline="") as f:
        first, second, third = csv.DictReader(f)
    for row in (first, second):
        assert row["raw_text"] == row["normalized_text"] == row["text_universal"] == MARKER
    assert third == rows[2]
    paired = tmp_path / "dakshina_hi.csv"
    write_rows(paired, [dict(native_text="copy", romanized_text="@account")])
    dest = tmp_path / "pair.csv"
    transform(paired, dest, set(), raw=True)
    assert dest.read_text(encoding="utf-8-sig").count(MARKER) == 2
