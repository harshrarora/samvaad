# SAMVAAD synthetic dataset provenance

Documentation recovered on **30 December 2026** from the generation code and
user-visible requests retained in this conversation. This is a retrospective
provenance supplement, not a claim that a complete experiment log existed when
the datasets were generated.

## 1. What is known and what is not

| Item | 3,000-row Punjabi-English | Older 200-row Punjabi-English | 2,800-row grievances |
|---|---|---|---|
| Tool/workflow | ChatGPT assistant authored templates; Python/Pandas expanded and exported them | Imported existing CSV; metadata described it as AI-authored synthetic | ChatGPT assistant authored scenarios and frames; Python/Pandas expanded and exported them |
| Exact historical model/version | Not recorded / not independently recoverable | Not recorded / not independently recoverable | Not recorded / not independently recoverable |
| Date | Conversation context places generation on 28 December 2026, Asia/Kolkata; exact run timestamp not recorded | Predates its upload into the restarted workflow; original date unknown | Conversation context places generation on 28 December 2026, Asia/Kolkata; exact run timestamp not recorded |
| Separate model API generation call | None in the recorded generator | Unknown | None in the recorded generator |
| Temperature, top-p, top-k, model seed, token budget | No API parameters were supplied by the generator; the chat model's decoding settings are unavailable | Unknown | No API parameters were supplied by the generator; the chat model's decoding settings are unavailable |
| Effective code seed | Pandas `sample(frac=1, random_state=551)` for row order | Unknown | Python `random.Random(551).shuffle(rows)` for row order |
| Original temporary script | `/tmp/gen.py`, no longer present in this runtime | Unavailable | `/tmp/g.py`, no longer present in this runtime |
| Recovered evidence | Complete frame and slot definitions; replay code; user request text | Earlier CSV inspection and downstream group metadata only | Complete 80-scenario definitions and frame lists; replay code; user request text |

**The seed 551 controls Python/Pandas row shuffling, not language-model sampling.**
Do not report temperature=0, temperature=0.7, an API model name, or an API seed
without an actual generation log. The model identifier used by a later chat
session does not establish the model used for earlier generations.

The Python 3.11.9 and package versions in the final handover describe the user's
later processing environment. They do not establish the assistant's original
generation environment. Versions in `replay_validation.json` describe this
retrospective replay only.

## 2. Punjabi-English batch: 3,000 rows

### Recorded construction

The code enumerated:

`15 topic blocks x 5 paired sentence frames x 10 English slots x 2 scripts x 2 surface forms = 3,000 rows`

There are eight university department blocks and seven general-topic blocks.
The general-topic blocks are all exported under `topic=general`; there are
1,400 general rows and 200 for each university department. There are 1,500
Latin-script and 1,500 mixed Latin-Gurmukhi rows.

Each frame pair belongs to one `paraphrase_group`, producing **75 groups of
40 rows**. The paired scripts, vocabulary substitutions, punctuation changes
and prefixes are related synthetic constructions, not independent responses.

For each base sentence, the second surface form was chosen deterministically:
when the frame index plus slot index was odd, add `oye ` / the corresponding
Gurmukhi prefix; otherwise append `?`. This creates exact-text variety but
limited semantic or structural diversity.

### Recorded templates

All 15 blocks, all English slot lists, and all 75 paired frames are in
`templates/punjabi_english_3000.json`. Examples from the recorded templates:

```text
mainu {} bare samajh nahi aayi
mera {} hale nahi aaya
{} ajj fer nahi chal reha
```

The complete source-language counterparts are preserved in the JSON file.
They have not been linguistically improved during recovery.

### Recorded post-processing

1. Construct a DataFrame from the enumerated combinations.
2. Apply `drop_duplicates('raw_text')`. The recorded final count and replay are
   both 3,000, so no combinations were lost through exact deduplication.
3. Shuffle with Pandas `sample(frac=1, random_state=551)`.
4. Assign `PE00001` through `PE03000` in shuffled order.
5. Check exact uniqueness, nonmissing text, presence of Latin characters and
   presence of Gurmukhi characters in mixed-script rows.
6. Export 14 columns using UTF-8 with BOM (`utf-8-sig`).

Language-presence flags and the `Punjabi-English` label were assigned by
construction, not verified by a separate language model or fluent reviewer.
The original `annotation_status` was `needs fluent review`.

## 3. Older Punjabi-English batch: 200 rows

The original generation was **not performed in the restarted workflow**.
The user uploaded `synthetic_punjabi_english_cleaned.csv` from prior work.
The earlier inspection recorded 200 rows, 31 columns, 100 recorded scenario
or paraphrase groups, 100 Latin rows, and 100 Gurmukhi-plus-Latin rows.
It covered ten everyday domains, with 20 rows per domain, and carried
AI-authored synthetic metadata and pending-review fields.

The recorded legacy partitions were 130 train, 30 validation and 40 synthetic
test rows. Those assignments were subsequently dropped during the merge;
they are not the final frozen project partitions.

These observations document the imported file, **not its generation process**.
The exact original model, prompt, temperature, sampling settings, seed,
authoring date, generation script and pre-import cleaning procedure remain
unavailable. The filename `cleaned` and the `normalized_text` column do not
prove which cleaning operations were used.

The original CSV is not mounted in the current runtime, so its old inspection
cannot be repeated here. No invented reconstruction of its generator is
included. This batch must retain a separate provenance status.

## 4. University grievances: 2,800 rows

### Recorded construction

`8 departments x 10 issue scenarios x 7 language categories x 5 frames = 2,800 rows`

The code authored **80 underlying scenarios**, ten per department. Each issue
stored English, Romanized Hindi, Romanized Punjabi, Hindi-script and
Punjabi-script phrasings, plus an English topic anchor. The seven exported
language categories were the project's fixed seven-class order.

Hinglish was formed using a Romanized Hindi issue inside English/mixed frames.
Punjabi-English used Romanized Punjabi or Gurmukhi issue text according to the
scenario/frame-index parity, with English/mixed frames. Native-script outputs
and mixed-script outputs were labeled by construction.

Each scenario generated 35 related rows (seven language categories by five
frames). `scenario_group` values were `G01_01` through the corresponding
`G08_10`, preserving the department/scenario relationship.

### Exact frame examples

The five recorded English frames were:

```text
{x}. Could someone resolve this?
I need help: {x}.
{x}; this is affecting my studies.
I reported this earlier: {x}. No action yet.
Please look into this urgently. {x}.
```

The Hinglish frames were:

```text
{x}. Please resolve this issue.
{a} ke baare mein help chahiye: {x}.
{x}, this is affecting my studies.
I already reported this, lekin {x}.
Please check the {a}, {x}.
```

The full multilingual definitions and all 80 scenarios are in
`templates/grievances_2800.json`. `{x}` is the issue clause and `{a}` is the
English topic anchor. Some original phrases contain borrowing, questionable
language labels or awkward grammar. They are retained in this recovery to
document what was actually generated, rather than silently repair history.

### Recorded post-processing

1. Strip surrounding whitespace from each authored scenario field.
2. Enumerate the scenario/language/frame combinations.
3. Shuffle with `random.Random(551).shuffle(rows)`.
4. Assign `SG0001` through `SG2800` in shuffled order.
5. Assert 2,800 rows, 2,800 unique raw texts and exactly 50 rows per
   language-department combination.
6. Export 11 columns using `utf-8-sig`, then read back and check equality.

The original fields included `annotation_status=pending human review` and
`eligible_for_training=False`. No independent human validation or second-model
validation is recorded. The original code asserted uniqueness; it did not
use a duplicate-dropping step for this batch.

## 5. External datasets and post-generation processing

**These two newly generated batches were not produced by combining Hugging
Face and Kaggle rows.** Although the conversation discussed those sources,
the recorded generation code did not load them, fetch examples, translate
source rows, call a model API, or use them as row-level seeds. The defensible
description is AI-authored templates and scenarios tailored to the project's
categories, expanded programmatically. The original row lineage of the older
200-row import cannot be independently reconstructed here.

Later operations are separate from generation:

- Notebook 06 merged the 3,000-row and imported 200-row Punjabi-English files
  into 3,200 rows, standardized metadata and removed the legacy partitions.
- Automated annotation, cleaning and grouping occurred in later notebooks.
- The project later proceeded without human review; it must not claim that
  those review-status fields were fulfilled.
- The grievance audit records 30 original grievance rows quarantined by the
  later annotation rules, leaving 2,770 in the frozen manifest.
- Corpus C robustness generation in Notebook 11B is a separate later process,
  not part of the original three batches covered here.

The decision not to submit an original generation notebook was **not** evidence
that no script was used. The assistant did use Python template-expansion code
for the two newer batches, and this should be disclosed.

## 6. What was recovered and verified now

The original temporary `.py` files are no longer present. The supplied replay
scripts were newly assembled from the code recorded in the conversation.
Their command-line wrappers and file layout are new; the template strings,
enumeration order, generation operations and shuffle settings are recovered.
They are not presented as preserved byte-for-byte copies of the original
script files.

Both replay scripts were executed successfully in an isolated directory.
Using the previously uploaded frozen `split_manifest.csv`, the verification
matched original row positions, candidate class IDs and SHA-256 hashes of
NFC-normalized, casefolded, whitespace-collapsed text:

| Batch | Replay rows | Rows available in manifest | Matching normalized-text hashes | Matching candidate labels |
|---|---:|---:|---:|---:|
| New Punjabi-English | 3,000 | 3,000 | 3,000 | 3,000 |
| University grievances | 2,800 | 2,770 | 2,770 | 2,770 |

The remaining 30 grievance rows are absent from the frozen manifest. This is
consistent with the earlier quarantine count but is not an independent
text-hash verification of those 30 original rows.

This verifies the recovered construction against retained project records;
it does not establish original CSV byte identity, exact historical prompts
beyond the recorded user requests, model identity or linguistic correctness.
No original project datasets, features, partitions or GitHub files were changed.

## 7. Suggested report wording

> Two synthetic batches were created through AI-assisted authoring of
> multilingual sentence templates and scenarios in a ChatGPT conversation,
> followed by deterministic Python/Pandas expansion. The Punjabi-English
> batch comprised 3,000 rows from 75 paired frame families, while the
> grievance batch comprised 2,800 rows from 80 scenarios rendered in seven
> language categories and five frames. Both used a code-level shuffle seed
> of 551. An additional 200-row synthetic Punjabi-English file was imported
> from earlier project work; its original generation prompts and settings
> were unavailable. Exact historical model identifiers and decoding
> parameters were not recorded. No Hugging Face or Kaggle rows were loaded
> by the two recovered generators. Labels were assigned by construction and
> later checked automatically, without independent human validation.
> Complete templates and replay scripts were recovered retrospectively from
> the conversation; retained-row normalized-text hashes were checked against
> the frozen project manifest.
