# Feature refit and export check

The original handover remains the reference for the reported results. To repeat the preparation in a separate build, follow [the source instructions](SOURCES.md) through 11B, then run the cells of notebooks 12, 13 and 14 in order. Keep the build separate from the checkout so imports use the generated modules. Only the earlier training rows fit the vocabulary, selectors and reducers. Notebook 14 validates and exports the build.

This run used Python 3.12.16 and the six versions in [requirements-handover.txt](../requirements-handover.txt). We executed the code cells sequentially against the corrected replay. The original and rebuilt training IDs, split row tables, class arrays and feature names matched byte for byte.

| Matrix group | Matrices | Exact files | Largest absolute difference |
|---|---:|---:|---:|
| Full | 30 | 30 | 0 |
| χ² and presence mutual information | 48 | 48 | 0 |
| Truncated SVD | 24 | 0 | 0.00059104 |
| PCA | 6 | 0 | 0.00000614 |
| LDA | 6 | 0 | 0.00003958 |

[Per-file comparison](refit_comparison.csv) uses the same relative paths in each features directory. For files with unequal SHA-256 digests we checked shapes and dtypes, then took the largest absolute entrywise difference. The largest occurred in language validation word TF-IDF with SVD. The earlier check with saved transformers held the fitted parameters fixed and therefore answers a different question.

We passed each set of hybrid-SVD validation matrices through the same two saved NumPy networks. All 9,481 language decisions and 415 grievance decisions agreed. The maximum absolute changes in class probability were 0.000394 and 0.000077 respectively, rounded upward. This sensitivity check does not establish identical results after retraining or for other models.

Notebook 14 checked 204 upstream file digests, 114 matrices, parent alignment and sampled reloads. Its model-ready ZIP contains the newly built features. The private coursework rehearsal separately includes the original handover, corrected exports, scripts, notebooks and report. Keep each fitted model with its own preprocessing artifacts.
