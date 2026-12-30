# Synthetic data provenance

Tanmay supplied a [retrospective account](../collection/synthetic_provenance/GENERATION_PROVENANCE.md), [user requests](../collection/synthetic_provenance/USER_REQUESTS.txt), [templates](../collection/synthetic_provenance/templates/) and reconstructed Python scripts on 30 December 2026. The recovered conversation places the two newer batches on 28 December. The exact run times, historical ChatGPT model/version, decoding settings and original temporary scripts were not recorded or preserved. The requests are excerpts, so they cannot establish the complete prompting context.

## How the batches were made

| Batch | Construction | Evidence and limits |
|---|---|---|
| 3,000 Punjabi-English | ChatGPT authored 15 topic blocks × 5 paired frames × 10 English slots × 2 scripts × 2 surface forms. Exact deduplication removed zero rows. pandas shuffled them before IDs were assigned. | [Replay](../collection/synthetic_provenance/replay_punjabi_english_3000.py) produces 75 families of 40 related rows. A prefix or question mark adds surface variety. |
| 200 imported Punjabi-English | An existing cleaned CSV from earlier work supplies 100 pairs across ten domains. Its previous 130/30/40 train/validation/test assignments were discarded. | The original authoring method, model, prompt, seed, date and cleaning procedure remain unknown. Neither recovered generator covers these rows. |
| 2,800 university grievances | ChatGPT authored 8 departments × 10 scenarios × 7 language categories × 5 frames. Python shuffled the 2,800 distinct messages before assigning IDs. | [Replay](../collection/synthetic_provenance/replay_grievances_2800.py) produces 80 groups of 35. The 50 rows per department and language are balanced by construction. |

Both scripts use **551 for row order only**. Neither calls a model API. Although the requests mention Hugging Face and Kaggle, the code reads no examples from either source. The supplied labels reflect intended categories. Template variants share wording and cannot be counted as independent student responses. Notebook 05 recorded zero survey rows. The project used provisional labels without independent fluent review.

## Independent check against the original CSVs

All ten [listed checksums](../collection/synthetic_provenance/SHA256SUMS.txt) matched. The loose Markdown and text files matched the packaged copies. Tanmay’s [retained-row check](../collection/synthetic_provenance/replay_validation.json) covered 3,000 and 2,770 rows. Our local verification additionally used the complete originals, including the 30 excluded grievances. Every field, header and row position agreed. The default Windows replay wrote CRLF line endings. Explicit LF with UTF-8 BOM reproduced the original bytes for both CSVs. The verified digests appear in [merge inputs](merge_inputs.csv) and [preparation inputs](input_manifest.csv). This establishes reproducible expansion from the templates. It cannot recover the earlier chat model or validate the linguistic quality.

## Files in `data/synthetic/`

| File | Shape | Evidence from the supplied file |
|---|---:|---|
| `synthetic_punjabi_english.csv` | 3,000 × 14 | 75 paraphrase groups, with 1,500 Latin and 1,500 mixed-script examples |
| `synthetic_punjabi_english_cleaned.csv` | 200 × 31 | 100 groups, with 100 Latin and 100 mixed-script examples. Reviewer and adjudication labels are empty. |
| `synthetic_punjabi_english_merged.csv` | 3,200 × 23 | 175 groups, with 1,600 examples per script category. All require review. |
| `synthetic_university_grievances.csv` | 2,800 × 11 | 400 examples per intended language, 350 per department and 80 scenario topics. These are observed counts. |

The 3,200-row file is derived from the first two inputs. Counting it again would double the Punjabi-English total. The grievance CSV is independent of the merge. Older files with the same names belong to another dataset version.

## Reproduced processing

1. [Notebook 06](../notebooks/collection%20%26%20preprocessing/06_punjabi_english_merge.ipynb) reads the 3,000-row batch first. It maps the supplement’s `domain` and `source_name` to `topic` and `source`, aligns the two schemas and preserves `raw_text`, `original_sample_id` and `source_file`.
2. It prefixes sample and group IDs with `new_` or `old_`, standardizes the language to `Punjabi-English` and sets the script category by detecting a character in the Gurmukhi block. It marks rows synthetic and pending review. The merge checks text order, nonempty text, casefolded duplicates and unique sample IDs. A separate replay reproduced the exact merged SHA-256 in [the preparation manifest](input_manifest.csv). The [two input hashes](merge_inputs.csv) were recorded from the delivery.
3. The language task retains all 3,200 examples, with 2,080 train, 480 validation and 640 test. Notebook 07 excludes 30 grievances under `possible_english_mixing_in_pure_roman` (5 Romanized Hindi and 25 Romanized Punjabi). The 2,770 retained grievances comprise 1,800 train, 415 validation and 555 test. These labels remain provisional.

## Read-only checks

Run from the project root with the private files and corrected replay present.

```sh
python collection/restore_sources.py --include-merge
python collection/verify_generation.py
python collection/verify_synthetic.py
```

The generation check compares the full exports in memory and checks retained hashes and label IDs. The final check reads the originals, retained rows and grievance candidates. It compares text, source IDs, merge order, group prefixes, labels, exclusions and review status. Its [recorded output](synthetic_lineage.json) contains aggregate counts only. See the [annotation guide](ANNOTATION_GUIDE.md) for the difference between upstream evidence and project review.
