# SAMVAAD synthetic provenance supplement

Start with `GENERATION_PROVENANCE.md`. This package supplements the existing
handover; it does not replace datasets, partitions, notebooks or matrices.

## Contents

- `GENERATION_PROVENANCE.md`: known facts, missing details and report wording.
- `USER_REQUESTS.txt`: recovered user-visible generation requests.
- `templates/punjabi_english_3000.json`: complete paired frames and vocabulary.
- `templates/grievances_2800.json`: complete scenarios and multilingual frames.
- `replay_punjabi_english_3000.py`: recovered generation logic with a new wrapper.
- `replay_grievances_2800.py`: recovered generation logic with a new wrapper.
- `verify_replay_against_manifest.py`: independent retained-row replay check.
- `replay_validation.json`: actual replay-check results from this recovery.
- `provenance_manifest.json`: machine-readable known/unknown metadata.
- `SHA256SUMS.txt`: checksums of the supplement's files, not the original data.

There is deliberately no invented generator for the older 200-row batch.

## Optional replay

Requires Python, Pandas and NumPy (the latter is a Pandas dependency).
These scripts call no AI API and need no API key. Run from this folder:

```bash
python replay_punjabi_english_3000.py --output-dir replayed_synthetic
python replay_grievances_2800.py --output-dir replayed_synthetic
python verify_replay_against_manifest.py --manifest /path/to/split_manifest.csv --report replay_validation_local.json
```

Replay is optional. Do not overwrite the frozen project data to add this
provenance documentation. The scripts refuse to replace existing outputs
unless `--allow-overwrite` is supplied deliberately.

Suggested repository location: `docs/synthetic_provenance/` with the contents
of this package preserved together. Do not replace the published handover ZIP.
Send this as a small supplementary audit package to the teammate.
