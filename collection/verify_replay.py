"""Compare a separate 07–11B replay with the supplied handover without editing either."""

import argparse
import csv
import hashlib
import json
from itertools import zip_longest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = "<Flags(allows_duplicate_labels=True)>"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def candidate_flags(path):
    flags = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["sample_id"]
            if key in flags or row["flags"] == ARTIFACT:
                raise ValueError(f"Invalid annotation record in {path.name}")
            flags[key] = row["flags"]
    return flags


def compare(original, replay, flags=None):
    """Require row order, every column and every non-metadata value to agree."""
    changed = 0
    count = 0
    with original.open(encoding="utf-8-sig", newline="") as left, replay.open(
        encoding="utf-8-sig", newline=""
    ) as right:
        before, after = csv.reader(left), csv.reader(right)
        names = next(before)
        if names != next(after) or len(set(names)) != len(names):
            raise ValueError(f"Invalid header in {original.name}")
        if flags is not None:
            sid, parent, col1, col2 = map(names.index, [
                "sample_id", "parent_sample_id", "flags", "annotation_flags"
            ])
        for count, (old, new) in enumerate(zip_longest(before, after), 1):
            if not old or not new or len(old) != len(names) or len(new) != len(names):
                raise ValueError(f"Row count or width mismatch in {original.name} at {count}")
            if flags is not None:
                expected = flags[new[parent] or new[sid]]
                for index in (col1, col2):
                    if new[index] != expected or old[index] not in (expected, ARTIFACT):
                        raise ValueError(f"Unexpected annotation in {original.name} at {count}")
                changed += int(old != new)
                old[col1] = old[col2] = expected
            if old != new:
                diff = [k for k, a, b in zip(names, old, new) if a != b]
                raise ValueError(f"Mismatch in {original.name} at row {count} in {diff}")
    if not count:
        raise ValueError(f"Empty input {original.name}")
    return dict(rows=count, corrected_rows=changed, original_sha256=sha(original),
                replay_sha256=sha(replay))


def verify(build, reference, through):
    data = build / "data"
    tables = data / "processed"
    output = {}
    for task in ("grievance", "language"):
        flags = candidate_flags(data / "annotated" / f"{task}_candidates.csv")
        files = [f"{task}_dataset.csv"]
        if through != "10":
            files.append(f"nlp/{task}_nlp.csv")
        for name in files:
            output[name] = compare(reference / name, tables / name, flags)
    exact = ["split_manifest.csv"]
    if through == "11B":
        exact.extend(["robustness/robustness_dataset.csv", "robustness/robustness_manifest.csv"])
    for name in exact:
        output[name] = compare(reference / name, tables / name)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="Separate replay root containing data/annotated and data/processed")
    parser.add_argument("--reference", type=Path, default=ROOT / "handover/data/processed")
    parser.add_argument("--through", choices=["10", "11", "11B"], default="11B")
    args = parser.parse_args()
    print(json.dumps(verify(args.build, args.reference, args.through), indent=2))
