# SAMVAAD model-ready handover

Extract the ZIP into a separate directory. Run model code from that directory
so `src.nlp` imports resolve. Use Python and package versions recorded in the
feature/reduction contracts and requirements-handover.txt. Joblib objects are
trusted local project files, not safe to load from arbitrary external sources.

## Datasets and model inputs

- `data/processed/language_dataset.csv` and `grievance_dataset.csv`: frozen A/B.
- `data/processed/label_map.json`: class IDs (language 0–6, department 0–7).
- `data/processed/split_manifest.csv`: global groups, partitions, three training folds.
- `data/processed/nlp/`: raw, cleaned and universal text, seven grievance route variants.
- `data/processed/robustness/`: C, separate evaluation-only synthetic challenge.

Example (run from the extracted root):
```python
import numpy as np
import pandas as pd
from scipy import sparse
import joblib
from pathlib import Path
from src.nlp.samvaad_features import fit_features, transform_features
from src.nlp.samvaad_reduction import fit_reducer, transform_reducer

base = Path("data/processed/features")
task = "language" # or grievance
part = "train"   # or val/test
rows = pd.read_csv(base/task/f"rows_{part}.csv")
y = np.load(base/task/f"y_{part}.npy", allow_pickle=False)
X = np.load(base/"reduced"/task/"hybrid"/"svd"/f"X_{part}.npy", allow_pickle=False)
assert len(rows) == len(y) == X.shape[0]
X_full = sparse.load_npz(base/task/"hybrid"/f"X_{part}.npz")
```

All matrix rows follow ascending sample_id within task and partition.
The full matrices include four CSR representations and a dense statistical
block. Selected feature matrices are sparse; SVD/PCA/LDA are dense, signed
projections. MultinomialNB is only valid for nonnegative inputs. Use GaussianNB
on appropriate dense signed inputs. Avoid densifying full text matrices.
128-dimensional SVD is a practical starting point for DNNs, not a tuned optimum.

## Cross-validation and integration (mandatory)

The exported matrices and fitted objects are outer-training-only assets.
Do NOT slice them to perform CV model selection: vocabulary, IDF, scalers,
selectors and reducers must be refitted on the current training fold.
Use the shared cv_fold and paraphrase_group columns, never independent splits.
Use validation for choices; freeze before opening test performance.
Use class IDs from label_map.json, not alphabetical ordering.

Direct: universal text -> fitted features -> department classifier.
Hard: group-disjoint OOF language predictions choose text_route_0..6 for
grievance training; for validation/test predict language with models fitted
only on eligible outer training data. Fit downstream features on routed
training text only.
Fusion: append seven aligned OOF language probabilities to universal features.
For downstream CV, generate OOF probabilities inside each outer training fold
and exclude the outer held-out groups throughout upstream fitting/tuning.
Keep probability columns in fixed language_order.
Oracle: replace predicted route with inherited reference language for
diagnostic comparison with the same fitted components; labels are provisional.
Never feed source, label, ID, group, partition or scenario metadata as predictors.
Report direct, hard, fusion and oracle on matched eligible test IDs.

Corpus C: never fit or tune on ANY variants, including train-parent variants.
Evaluate partition=test and evaluation_role=held_out_robustness_test after
model freeze, by challenge_family and matched parent IDs. Report rule-covered
mechanism checks separately; group variants for uncertainty estimates.

## Limitations

All grievance examples are synthetic; labels are provisional, not independently
human verified. The split is scenario/group-disjoint under recorded lexical
checks, not a guarantee of semantic independence or unseen real writers.
English underrepresentation, source and length confounding remain.
On clean grievance test text, all seven routes produce identical text;
rule-covered robustness test includes only Romanized Hindi and Hinglish.
No final classifiers, OOF predictions, CV refits or model results are supplied
by this data handoff. Compare methods using actual results, including failures.

## Submission

This is the model-ready package, not the final assignment ZIP. Original
raw/synthetic sources and intermediate annotated/cleaned corpora are retained
separately on the data owner's machine; source files are required for a full
reproduction of earlier notebooks. Model code and report must be added by
the team. Notebook copies reflect the files found locally at export time.
