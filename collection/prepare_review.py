"""Build a private, text-masked review copy. This does not certify anonymization."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTACT = re.compile(
    r"(?<!\d)\d{10,14}(?!\d)"
    r"|(?<!\d)[6-9](?:\d{4}[ -]\d{5}|\d{2}[ -]\d{3}[ -]\d{4})(?!\d)"
    r"|[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
)
WEB = re.compile(r"@|＠|https?\s*:|\bwww\s*\.|\bt\.co/", re.IGNORECASE)
MARKER = "[CONTACT WITHHELD]"
RAW_COLUMNS = ["Sentences", "Predicted tags"] + [f"Annotated by: Annotator {i}" for i in range(1, 4)]
# Zero-based CSV records, reviewed against docs/input_manifest.csv, never physical lines.
RAW = {
    "comi_LID_train.csv": {5614, 8615, 11731, 22301, 22515, 23551},
    "comi_LID_test.csv": {3758},
}
RETAINED = {"comi_LID_test.csv:3758", "comi_LID_train.csv:11731", "comi_LID_train.csv:5614"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def mask_source(row):
    # An address may be split across token dictionaries. Withhold all representations.
    if set(row) != set(RAW_COLUMNS):
        raise ValueError("Unexpected COMI-LINGUA schema")
    return {key: MARKER if key == "Sentences" else "[]" for key in row}


def mask_derived(row):
    row = row.copy()
    for key in ("raw_text", "normalized_text", "text_universal"):
        if key in row:
            row[key] = MARKER
    return row


def transform(source, target, expected, *, raw):
    """Keep record alignment and reject unexpected contact candidates before release."""
    seen = set()
    withheld = []
    count = 0
    paired = raw and source.name == "dakshina_hi.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open(encoding="utf-8-sig", newline="") as src, target.open(
        "x", encoding="utf-8-sig", newline=""
    ) as dst:
        rows = csv.DictReader(src)
        if paired:
            text = ["native_text", "romanized_text"]
        elif raw:
            if rows.fieldnames != RAW_COLUMNS:
                raise ValueError("Unexpected source schema")
            text = ["Sentences"]
        else:
            text = ["raw_text", "normalized_text"]
            if source.name.endswith("_nlp.csv"):
                text.append("text_universal")
            if not set(text + ["sample_id", "partition"]).issubset(rows.fieldnames):
                raise ValueError("Missing processed columns")
        writer = csv.DictWriter(dst, fieldnames=rows.fieldnames)
        writer.writeheader()
        for count, row in enumerate(rows, 1):
            key = count - 1 if raw else row["sample_id"]
            candidate = bool(CONTACT.search(row[text[0]]))
            if candidate != (key in expected):
                raise ValueError(f"Contact candidates changed in {source.name} at record {count - 1}")
            if candidate:
                if key in seen or (not raw and row["partition"] != "train"):
                    raise ValueError("Unexpected duplicate or held-out record")
                seen.add(key)
            if candidate or any(WEB.search(row[col]) or CONTACT.search(row[col]) for col in text):
                withheld.append(key)
                if paired:
                    for col in text:
                        row[col] = MARKER
                else:
                    row = mask_source(row) if raw else mask_derived(row)
            if any(CONTACT.search(row[col]) or WEB.search(row[col]) for col in text):
                raise ValueError(f"Residual candidate in {source.name} at record {count - 1}")
            writer.writerow(row)
    if seen != expected:
        raise ValueError(f"Missing reviewed records in {source.name}")
    return {"rows": count, "withheld": sorted(withheld), "contact_candidates": len(seen), "remaining_pattern_rows": 0,
            "original_sha256": digest(source), "review_sha256": digest(target)}


def build(root, output):
    with (root / "docs/input_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        hashes = {row["source_file"]: row["sha256"] for row in csv.DictReader(stream)}
    replay = root / "replay-private"
    checked = json.loads((replay / "comparison.json").read_text(encoding="utf-8-sig"))
    jobs = []
    for name, indices in {**RAW, "dakshina_hi.csv": set()}.items():
        jobs.append((root / "data/raw" / name, "data/raw/" + name, hashes[name], indices, True))
    for name in ("language_dataset.csv", "nlp/language_nlp.csv"):
        jobs.append((replay / "data/processed" / name, "data/processed/" + name,
                     checked[name]["replay_sha256"], RETAINED, False))
    for source, _, sha, _, _ in jobs:
        if digest(source) != sha:
            raise ValueError(f"Source changed. Review {source.name} before redaction.")
    # A failed build never receives a completion manifest. Never reuse an existing folder.
    output.mkdir(parents=True, exist_ok=False)
    records = {}
    for source, relative, sha, expected, raw in jobs:
        info = transform(source, output / relative, expected, raw=raw)
        if info["original_sha256"] != sha:
            raise ValueError(f"Source changed during review of {source.name}")
        records[relative] = info
    report = {"status": "private review only", "scope": "five replacement CSVs",
              "raw_row_index": "zero-based, excluding header",
              "limits": "Names, obfuscated contacts and identifying context may remain. Do not redistribute.",
              "files": records}
    with (output / "review_manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New private folder outside the original datasets")
    args = parser.parse_args()
    result = build(ROOT, args.output)
    for name, info in result["files"].items():
        print(name, info["rows"], "records,", len(info["withheld"]), "withheld,",
              info["remaining_pattern_rows"], "rows with detected patterns")
    print(result["limits"])
