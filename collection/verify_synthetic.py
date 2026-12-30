"""Verify synthetic input lineage and provisional labels without emitting source text."""

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "synthetic_punjabi_english"
MERGED = BASE + "_merged.csv"
GRIEVANCE = "synthetic_university_grievances.csv"


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_merge(folder):
    merged = list(records(folder / MERGED))
    require(len(merged) == 3200, "Unexpected merge size")
    offset = 0
    for name, prefix, size in [(BASE + ".csv", "new_", 3000), (BASE + "_cleaned.csv", "old_", 200)]:
        batch = list(records(folder / name))
        require(len(batch) == size, f"Unexpected count in {name}")
        for source in batch:
            row = merged[offset]
            for key, expected in {
                "source_file": name, "original_sample_id": source["sample_id"],
                "sample_id": prefix + source["sample_id"], "raw_text": source["raw_text"],
                "paraphrase_group": prefix + source["paraphrase_group"],
                "language_label": "Punjabi-English", "eligible_for_training": "False",
                "review_required": "True", "is_synthetic": "True",
                "reviewer_1_label": "", "reviewer_2_label": "", "adjudicated_label": "",
            }.items():
                require(row[key] == expected, f"Merge mismatch at record {offset} in {key}")
            offset += 1
    require(len({r["sample_id"] for r in merged}) == len(merged), "Repeated merged ID")
    return merged


def check_retention(source, rows, expected_indices, task):
    seen, counts = set(), Counter()
    for row in rows:
        i = int(row["source_row"])
        require(i in expected_indices and i not in seen, f"Unexpected {task} source index {i}")
        seen.add(i)
        original = source[i]
        require(row["original_sample_id"] == original["sample_id"], f"ID mismatch at {task} {i}")
        keys = ["raw_text", "language_label"]
        if task == "grievance":
            keys += ["department_label", "scenario_topic"]
        for key in keys:
            require(row[key] == original[key], f"Changed {key} at {task} {i}")
        require(row["human_verified"] == row["eligible_for_training"] == "False"
                and row["eligible_for_provisional_modeling"] == "True"
                and row["is_synthetic"] == "True" and row["annotation_status"] == "automated_candidate",
                f"Review status changed at {task} {i}")
        counts[row["partition"]] += 1
    require(seen == expected_indices, f"Missing retained rows for {task}")
    return dict(counts)


def verify(root):
    folder = root / "data/synthetic"
    replay = root / "replay-private/data"
    merged = check_merge(folder)
    grievances = list(records(folder / GRIEVANCE))
    require(len(grievances) == 2800, "Unexpected raw grievance count")
    candidates = list(records(replay / "annotated/grievance_candidates.csv"))
    require(len(candidates) == len(grievances), "Grievance candidate count mismatch")
    keep, excluded = set(), Counter()
    for i, (source, row) in enumerate(zip(grievances, candidates)):
        require(row["source_file"] == GRIEVANCE and int(row["source_row"]) == i
                and row["original_sample_id"] == source["sample_id"]
                and all(row[k] == source[k] for k in ("raw_text", "language_label", "department_label")),
                f"Grievance candidate mismatch at {i}")
        if row["eligible_for_next_stage"] == "True":
            keep.add(i)
        else:
            require(row["blocking_reasons"] == "possible_english_mixing_in_pure_roman",
                    f"Unexpected exclusion at {i}")
            excluded[row["language_label"]] += 1
    require(excluded == {"Romanized Hindi": 5, "Romanized Punjabi": 25}, "Exclusion counts changed")
    summary = {"merge_rows": len(merged), "merge_groups": len({r["paraphrase_group"] for r in merged}),
               "merge_scripts": dict(Counter(r["script"] for r in merged)),
               "grievance_raw": len(grievances), "grievance_excluded": dict(excluded)}
    for task, name, source, indices in [
        ("language", MERGED, merged, set(range(len(merged)))),
        ("grievance", GRIEVANCE, grievances, keep),
    ]:
        rows = records(replay / "processed" / f"{task}_dataset.csv")
        selected = (r for r in rows if r["source_file"] == name)
        summary[task + "_retained"] = check_retention(source, selected, indices, task)
    return summary


if __name__ == "__main__":
    print(json.dumps(verify(ROOT), indent=2, sort_keys=True))
