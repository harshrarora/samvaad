"""Restore the private notebook-07 inputs from local files, or verify them offline."""

import argparse
import csv
import hashlib
import io
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs" / "input_manifest.csv"
MERGE_INPUTS = ROOT / "docs" / "merge_inputs.csv"
ARCHIVE = "dakshina_dataset_v1.0.tar"
URL = "https://storage.googleapis.com/gresearch/dakshina/" + ARCHIVE


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check_file(path, row):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
            return "hash mismatch"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        records = csv.reader(stream)
        next(records, None)
        count = sum(1 for _ in records)
    if count != int(row["input_rows"]):
        return f"row count mismatch ({count})"
    return "verified"


def write_new(path, data):
    """Never replace an existing input, even when it differs."""
    if path.exists():
        if digest(path.read_bytes()) != digest(data):
            raise ValueError(f"Conflicting existing file: {path.name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)


def dakshina(archive, lang):
    """Reproduce notebook 01 from the two specific members, without unpacking the tar."""
    import pandas as pd

    member = f"dakshina_dataset_v1.0/{lang}/romanized/{lang}.romanized.rejoined.tsv"
    with tarfile.open(archive, "r:") as tar:
        info = tar.getmember(member)
        if not info.isfile():
            raise ValueError(f"Not a regular member: {member}")
        data = tar.extractfile(info).read()
    frame = pd.read_csv(
        io.BytesIO(data), sep="\t", header=None, names=["native_text", "romanized_text"],
        dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE,
    )
    frame["source_row"] = range(len(frame))
    frame["source_file"] = member
    frame["source_url"] = URL
    frame["license"] = "CC BY-SA 4.0"
    frame["language"] = lang
    # Notebook 01 was run on Windows. Preserve its exact CSV byte format everywhere.
    return frame.to_csv(index=False, lineterminator="\r\n").encode("utf-8-sig"), data


def restore(row, source, dest):
    name = row["source_file"]
    aliases = [name]
    if name.startswith("comi_LID_"):
        aliases.append(name.removeprefix("comi_"))
    for candidate in (source / alias for alias in aliases):
        if candidate.is_file():
            data = candidate.read_bytes()
            if digest(data) != row["sha256"]:
                return "rejected wrong source hash"
            write_new(dest, data)
            break
    else:
        if name not in ("dakshina_hi.csv", "dakshina_pa.csv") or not (source / ARCHIVE).is_file():
            return "missing"
        lang = Path(name).stem.split("_")[-1]
        data, original = dakshina(source / ARCHIVE, lang)
        if digest(data) != row["sha256"]:
            return "rejected wrong Dakshina export"
        write_new(dest.parent / "dakshina" / f"{lang}.romanized.rejoined.tsv", original)
        write_new(dest, data)
    return check_file(dest, row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-dir", type=Path, help="Flat folder of original inputs. Omit for read-only verification.")
    parser.add_argument("--include-merge", action="store_true", help="Also check the two notebook 06 source files.")
    args = parser.parse_args()
    with MANIFEST.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 7 or len({r["source_file"] for r in rows}) != 7:
        parser.error("Expected seven distinct inputs in the frozen manifest.")
    if args.include_merge:
        with MERGE_INPUTS.open(encoding="utf-8-sig", newline="") as stream:
            extra = list(csv.DictReader(stream))
        if len(extra) != 2 or {r["source_file"] for r in extra} != {
            "synthetic_punjabi_english.csv", "synthetic_punjabi_english_cleaned.csv"
        }:
            parser.error("Expected the two original notebook 06 inputs.")
        rows.extend(extra)
    passed = 0
    for row in rows:
        name = row["source_file"]
        folder = "synthetic" if name.startswith("synthetic_") else "raw"
        if Path(name).name != name or row["relative_path"].replace("\\", "/") != f"data/{folder}/{name}":
            parser.error("Unexpected source path in manifest.")
        dest = ROOT / "data" / folder / name
        if dest.exists():
            status = check_file(dest, row)
        elif args.from_dir is not None:
            status = restore(row, args.from_dir, dest)
        else:
            status = "missing"
        passed += status == "verified"
        print(f"{name} ({row['input_rows']} rows): {status}")
    print(f"{passed}/{len(rows)} inputs verified. This check does not clear files for redistribution.")
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
