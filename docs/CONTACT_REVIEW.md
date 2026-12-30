# Contact review before packaging

**Private review only.** The original corpus and the masked review copy both contain potentially identifying material. Neither has been cleared for redistribution. This review covers selected contact patterns and local paths.

## Findings

The screen checked the source text in all nine input CSVs for contiguous 10–14 digit sequences, selected separated mobile-number formats and email-shaped strings. The seven matching records below all come from COMI-LINGUA. Indices start at zero after the header. A match is a review flag, not a confirmed identification.

| Source | Flagged row indices | Retained in language training |
|---|---|---|
| `comi_LID_train.csv` | 5614, 8615, 11731, 22301, 22515, 23551 | 5614, 11731 |
| `comi_LID_test.csv` | 3758 | 3758 |

The provider’s two files share one of these messages. The provider’s split name does not determine the SAMVAAD partition. The affected retained records occur only in training. The original files and fitted models remain unchanged.

## Expanded private review

The second pass also withholds records containing an at-sign (including fullwidth), HTTP(S) links, www prefixes or t.co paths. The rule deliberately catches some non-identifiers. It covers the sentence and its repeated annotations for COMI-LINGUA, both scripts in the Hindi Dakshina CSV, and the raw, normalized and universal text columns in the derived language exports. It preserves source attribution fields.

| Private review copy | Withheld rows | What changes |
|---|---:|---|
| COMI-LINGUA train | 3,491 | Withhold the sentence and clear all four token representations |
| COMI-LINGUA test | 294 | Same treatment |
| Dakshina Hindi | 1 | Withhold both paired texts |
| Language dataset | 1,557 | Withhold all text forms for each affected ID |
| Language NLP export | 1,557 | Same IDs, including the universal text |

The 1,557 retained examples comprise 1,012 training, 245 validation and 300 test rows. The two derived counts overlap completely. The initial seven contact candidates are included in the source totals. The screen found zero residual matches in the checked text columns after masking. The raw provider copies have overlapping content, so adding the counts would overstate the number of distinct messages.

To repeat from the project root, supply a new private output directory. The earlier contact-only copy is superseded. The script checks the five input digests, rejects changes to the original contact candidates, and writes a manifest only on completion.

```sh
python collection/prepare_review.py replay-private/contact-and-link-review
```

The manifest includes the source and replacement hashes, record counts and withheld positions or IDs. The marker replaces complete messages. IDs, labels, text hashes and lengths still refer to the originals. **These files are for review only.** They cannot reproduce the original inputs, features or model scores.

## Sharing decision

The private rehearsal ZIP contains original data, including detected contacts, raw TSVs, vocabulary, trained artifacts and corrected exports. Keep it local. A masked review folder does not sanitize an archive or a model. Names, contextual references, obfuscated identifiers, other URL formats and encoded fields may remain. The source owner and instructor need to confirm the permitted access channel and which materials may be submitted. For a redacted release, review every representation, exclude private artifacts, document changed hashes and repeat the affected experiments or clearly limit the reproducibility claim.
