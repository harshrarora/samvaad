# SAMVAAD Data Schema & Annotation Policy

Matches **Blueprint Rev 02 (Section 9, Page 14)** and **Survey Kit (Pages 22–23)**.

## 1. Canonical Dataset Columns (`data/processed/samvaad_corpus.csv`)

- `grievance_id` — Unique row ID
- `participant_id` — Anonymous writer group ID (never used as model feature)
- `raw_text` — Exact permitted grievance text (`SKIP`, empty, PII, prompt-copied rows excluded)
- `source` — `survey_form_a`, `survey_form_b`, `auxiliary_dakshina`, etc.
- `prompt_id` — Scenario number (audit only; NEVER passed to any model)
- `language_label` — `English` | `Hindi` | `Romanized_Hindi` | `Hinglish` | `Punjabi` | `Romanized_Punjabi` | `Punjabi_English`
- `script` — `Latin` | `Devanagari` | `Gurmukhi` | `Mixed`
- `hindi_present`, `english_present`, `punjabi_present`, `code_mixed` — Binary `0/1` audit & multi-label flags
- `department` — `Academics` | `Examination` | `Placement` | `Finance` | `Hostel_Maintenance` | `Mess_Food` | `IT_Services` | `Library`
- `secondary_department` — Optional overlapping office (e.g., portal login issues)
- `ambiguity` — `clear` | `ambiguous`
- `annotation_status` — `pilot` | `single_annotated` | `double_annotated` | `adjudicated` | `excluded`
- `paraphrase_group` — Shared ID keeping variant/corrupted pairs strictly on the same split side
- `partition` — `train` | `val` | `test` | `robustness_stress`

## 2. Hard Non-Negotiable Rules

1. **Grouped Splits Only:** All rows sharing a `participant_id` or `paraphrase_group` MUST stay in the same `partition` (`train` / `val` / `test`).
2. **Negation Preservation:** Normalizers and stopword filters MUST preserve negations (`not`, `no`, `never`, `nahi`, `nhi`, `nai`, `na`, `mat`).
3. **Blind Annotation & Agreement:** Annotators label `raw_text` WITHOUT seeing `prompt_id` or invitation source. Fluent Punjabi readers double-label all Punjabi rows and compute Cohen's kappa.
4. **No Leaked Fitting:** TF-IDF, SVD, PCA, Chi2, scalers, PPMI, and Stage-1 OOF probabilities are fit on `train` folds ONLY.
