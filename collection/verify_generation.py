"""Replay the two recovered generators in memory and check the entire source CSVs."""

from hashlib import sha256
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUPPLEMENT = ROOT / "collection/synthetic_provenance"


def main():
    for entry in (SUPPLEMENT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        digest, name = entry.split("  ", 1)
        if sha256((SUPPLEMENT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed supplement file: {name}")

    sys.path.insert(0, str(SUPPLEMENT))
    from verify_replay_against_manifest import build_pe, build_gr, verify

    for filename, build in [
        ("synthetic_punjabi_english.csv", build_pe),
        ("synthetic_university_grievances.csv", build_gr),
    ]:
        frame = build()
        # Original exports used a UTF-8 BOM and LF even on a Windows checkout.
        data = frame.to_csv(index=False, lineterminator="\n").encode("utf-8-sig")
        if data != (ROOT / "data/synthetic" / filename).read_bytes():
            raise ValueError(f"Source replay differs for {filename}")
        print(filename, frame.shape, "exact CSV match", sha256(data).hexdigest())

    manifest = pd.read_csv(ROOT / "handover/data/processed/split_manifest.csv",
                           dtype=str, keep_default_na=False)
    if not manifest.sample_id.is_unique:
        raise ValueError("Duplicate sample IDs in frozen manifest")
    results = verify(manifest)["datasets"]
    for name, expected in [("punjabi_english_3000", 3000), ("grievances_2800", 2770)]:
        check = results[name]
        if check["compared_retained_rows"] != expected or check["mismatch_ids"]:
            raise ValueError(f"Retained rows or labels differ for {name}")
        print(name, expected, "retained text hashes and labels matched")


if __name__ == "__main__":
    main()
