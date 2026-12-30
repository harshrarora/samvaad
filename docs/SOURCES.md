# SAMVAAD source records and offline replay

Use [input_manifest.csv](input_manifest.csv) to identify the seven inputs consumed by notebook 07. This is the original manifest from `handover/data/annotated/`, whose SHA-256 is recorded in [the handover inventory](../results/handover/archive_inventory.csv). The names `train` and `test` in COMI-LINGUA refer to the provider's files. SAMVAAD removes duplicates, links groups and creates its own partitions.

## Restore and verify

Run from the project root on Python 3.11 or newer. The default command only reads files. It checks SHA-256 and parses CSV records, including multiline text. Exit code 1 indicates missing or mismatched inputs.

```sh
python collection/restore_sources.py
python collection/restore_sources.py --include-merge --from-dir "path/to/originals"
python collection/restore_sources.py --include-merge
```

Use a flat folder containing the named CSVs or the original Dakshina tar and COMI-LINGUA LID pair. The restore command accepts only matching bytes, skips missing inputs and never overwrites existing files. Repeat with another source folder if necessary. Tar conversion uses pandas as in notebook 01. The handover environment used pandas 3.0.5.

Start the frozen preparation replay at notebook 07 only after all seven inputs pass. Use a separate build directory for notebooks 07–14 because later notebooks regenerate outputs and modules. The two additional inputs in [merge_inputs.csv](merge_inputs.csv) have locally recorded hashes from the teammate delivery. In an empty build directory with just those two files in `data/synthetic/`, notebook 06 reproduced the 3,200-row merged file byte for byte against the independent notebook 07 manifest. Keep the supplied merged file separate during this step. Notebook 06 refuses to overwrite it. A new collection through 01–03 belongs in a separate folder. Notebook 02 queries random pages, so rerunning it cannot recover the frozen material.

## Input provenance

| Input under data/ | Rows | Origin and processing |
|---|---:|---|
| raw/dakshina_hi.csv | 10,000 | Hindi native and Romanized sentence pairs from the original paired TSV, with source row and license metadata added by 01. |
| raw/dakshina_pa.csv | 10,000 | Punjabi paired sentences, same transformation as Hindi. |
| raw/comi_LID_train.csv | 30,487 | Original LID_train.csv, renamed without changing bytes. |
| raw/comi_LID_test.csv | 5,000 | Original LID_test.csv, renamed without changing bytes. |
| raw/english_wikipedia.csv | 200 | Snapshot verified. Notebook 02 requests introductory extracts, title, page and revision IDs, permanent links, collection time and license. Keep the original rows including articles excluded later. |
| synthetic/synthetic_punjabi_english_merged.csv | 3,200 | AI-assisted examples merged in 06 from synthetic_punjabi_english.csv (3,000) and synthetic_punjabi_english_cleaned.csv (200). Reviewer fields are provisional. |
| synthetic/synthetic_university_grievances.csv | 2,800 | AI-assisted messages with intended language, department and scenario labels. Notebook 07 retains 2,770 provisional rows. The 1,232-row file with the same name is from another version. |

### Dakshina

Roark et al., [Processing South Asian Languages Written in the Latin Script](https://aclanthology.org/2020.lrec-1.294/), LREC 2020. [Dataset and attribution](https://github.com/google-research-datasets/dakshina), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Preserve the supplied README and attribution with both paired members and mark the derived CSVs as modified through the added metadata. The two members come from `dakshina_dataset_v1.0/{lang}/romanized/`. Private copies are under `data/raw/dakshina/`.

| [Archive](https://storage.googleapis.com/gresearch/dakshina/dakshina_dataset_v1.0.tar) or member | SHA-256 |
|---|---|
| dakshina_dataset_v1.0.tar | 83530bec211893d9df429298f42e63c350c25ad56f9f5172f85edb0575ee5b03 |
| hi.romanized.rejoined.tsv | b76ed65680986c8f93552a5946c97f02b1c48a2ed9491fa42cea64f094c12894 |
| pa.romanized.rejoined.tsv | f6a7c99a336922d0adfafa9d83e1d22bd40b4c0bca37fd7ef4d750fa68db7db5 |

### COMI-LINGUA

Sheth, Beniwal and Singh, [COMI-LINGUA](https://aclanthology.org/2025.findings-emnlp.422/), Findings of EMNLP 2025. [Lingo Research Group, IIT Gandhinagar](https://huggingface.co/datasets/LingoIITGN/COMI-LINGUA), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Preserve the dataset card in `data/raw/COMI-LINGUA-README.md`. Notebook 07 derives sentence labels from the three source token annotations. Upstream files overlap by 4,120 exact test sentences. Preserve the original split only as provenance. Exclude the unrelated MLI files.

### Wikipedia and generated sources

Retain attribution to the contributors through each permanent revision URL and record edits, license and any exceptions under the [Wikimedia reuse terms](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use#7._Licensing_of_Content). The processed segments cannot reconstruct the original introductions. Wikipedia retrieval timestamps are in the supplied snapshot. See [synthetic provenance](SYNTHETIC_PROVENANCE.md) for the four CSVs, verified merge and retention evidence. Tanmay supplied reconstructed scripts, templates and user requests for 5,800 rows. Verify them with `python collection/verify_generation.py`. The older 200-row generation method and historical model versions and decoding settings remain unknown. The interactive survey and permission-gated university references were not training inputs.

## Privacy before packaging

Keep originals and review copies local and out of Git. A targeted screen found seven COMI-LINGUA source records with potential phone numbers or email addresses. Three retained texts are in the language training partition. A duplicate occurs in both provider files. See [the contact review](CONTACT_REVIEW.md) for the masked copy, limitations and checks. An expanded pass also withholds at-sign and link matches in five private copies. The originals and fitted artifacts still require a sharing decision. Preserve original checksums for private verification and record separate hashes for any permitted submission copy.

## Checking a separate replay

Use the project root as the working directory in a private build. Put verified inputs in the paths listed above and execute 07, 08, 09, 10, 11 and 11B in that order. Start a fresh kernel for each notebook. Notebook 11 uses source inspection to export its normalization functions, so run it in a notebook kernel or a runner that preserves cell source. No network collection is required. From the original checkout compare the outputs with the model-ready handover.

```sh
python collection/verify_replay.py "path/to/build" --through 10
python collection/verify_replay.py "path/to/build" --through 11B
```

The checker compares CSV fields in row order, including labels, text, group IDs and fold assignments. Only the two annotation fields may differ. It checks both against the annotation candidate, using the parent article for Wikipedia segments. It also compares the split manifest and, at 11B, both robustness tables. The command prints counts and SHA-256 digests without printing messages.

The supplied handover remains intact. The corrected local build goes in Git-ignored `replay-private/`. For the 65,969 original rows, the supplied `flags` and `annotation_flags` contained a pandas object description. Notebook 09 now copies the actual column. The corrected base exports agree on all other fields and the split manifest is byte-identical. Use the replay for annotation review. Do not mix hash contracts across builds.
