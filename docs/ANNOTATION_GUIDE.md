# SAMVAAD annotation guide

## Status of the evaluated data

The two primary exports contain **65,969 provisional examples**. Every row has `annotation_status=automated_candidate`, `human_verified=False`, `eligible_for_training=False` and `eligible_for_provisional_modeling=True`. The experiments used the provisional modeling flag. No completed project-level blind review or inter-annotator agreement result is documented.

| Export under `data/processed/` | Label evidence |
|---|---|
| `language_dataset.csv` (63,199) | 39,280 Dakshina source-language and paired transliteration rows, 19,934 COMI-LINGUA sentences derived from source token votes, 785 English Wikipedia segments and 3,200 intended Punjabi-English labels |
| `grievance_dataset.csv` (2,770) | Intended language and department supplied with AI-assisted examples. Screening excluded 30 of 2,800 candidates. |
| `robustness/robustness_dataset.csv` (6,149 variants) | Labels and partitions inherited from grievance parents. These variants are dependent observations. |

COMI-LINGUA provides upstream human token annotations. The sentence-level labels are derived by the project. The merged synthetic file has empty `reviewer_1_label`, `reviewer_2_label` and `adjudicated_label` columns. See [synthetic provenance](SYNTHETIC_PROVENANCE.md) for the evidence available by batch.

## Working with the exports

- Join on `sample_id` and trace inputs with `source_file`, zero-based `source_row`, `original_sample_id` and any upstream IDs. Wikipedia segments also reference a parent. The two tasks use `language_label` and, for grievances, `department_label`. Use `label_map.json` for class names and IDs.
- Inspect `label_basis`, `annotation_flags`, `blocking_reasons` and the candidate files when auditing exclusions. Use the corrected local `replay-private/data/processed/` exports. The historical handover stored a pandas object description in two flag fields.
- Keep `paraphrase_group` together across partitions and training folds. Reserve IDs, source metadata, review status and grouping fields for auditing. Preserve negation through normalization. The [project report](../report/SAMVAAD_Project_Report.md) describes where the original CV procedure used features fitted before inner splitting and the subsequent correction.

## Planned human review

The blueprint and survey kit describe a future collection and review process. A single `samvaad_corpus.csv`, participant fields, prompt IDs and adjudicated survey labels are outside the evaluated export schema.

1. For consented survey data, screen for identifying details, copied prompts, empty responses and opt-outs. Keep each writer’s submissions together across partitions.
2. Present text without the prompt ID, intended labels or invitation source. Have independent fluent reviewers record language, script, code-mixing, department and any ambiguity. The plan calls for two fluent reviewers for Punjabi examples.
3. Preserve both independent labels before discussing disagreements. Record the reviewed count and agreement by task, including Cohen’s kappa where appropriate. Keep adjudication separate from the original labels.
4. Version any reviewed dataset separately. Document changes to eligibility, labels, exclusions and splits before running new experiments. The current results refer to the provisional version.
