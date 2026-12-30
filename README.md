# SAMVAAD - System for Multilingual Grievance Analysis and Intelligent Routing

**UCS551: Conversational AI: Accelerated Data Science**

A multi-stage, language-aware classification pipeline for multilingual and code-mixed university grievance routing using statistical/NLP feature representations, traditional ML baselines, and neural networks implemented strictly from scratch in NumPy.

---

See the [UCS551 evaluation guide](docs/UCS551_EVALUATION_GUIDE.md) for Tasks 1–9, worked calculations and remaining submission items.

## Run the UCS551 notebooks

Start in the project folder containing `notebooks/`, `src/` and `requirements.txt`. The two model notebooks use the supplied `handover/data/processed/` folder, the saved tables and figures under `results/`, and the fitted checkpoints under `results/models/`. Keep their relative paths intact. The Git checkout alone omits large data and model files.

Use Python 3.12. The following commands use a separate environment on Windows. If you already have an isolated course environment, install the requirements there and select that kernel.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m notebook
```

In Jupyter, open each notebook and choose **Restart Kernel and Run All Cells**.

1. [Traditional ML](notebooks/02_ml_baselines.ipynb) works through a Naive Bayes prediction, fits KNN, a decision tree, a random forest and multinomial Naive Bayes on the same grievance training data, then tunes smoothing with grouped cross-validation. The later sections read the saved comparison tables.
2. [DNN from scratch](notebooks/03_dnn_scratch.ipynb) puts examples in columns, initializes weights and implements forward propagation, cross-entropy, backpropagation, mini-batch updates and prediction in NumPy. It checks one update against the reusable network, runs a numerical gradient check and reloads the saved models. The short training exercise is separate from the reported full experiments.

For Tasks 1–3, use the [collection and preprocessing notebooks](notebooks/collection%20%26%20preprocessing/). Notebooks 01–05 collect new material and can require network access, permission or consent. Notebook 06 merges the supplied batches. To reproduce the recorded preparation, use the verified source files and run 07–11, 11B, then 12–14 in a separate project copy. The later notebooks write data, source modules and handover artifacts. See [source verification](docs/SOURCES.md).

**Tested environment.** Windows, Python 3.12.16, Jupyter Notebook 7.7.0 and IPython kernel 7.4.0. The main requirements file includes the exact [handover versions](requirements-handover.txt) for NumPy, pandas, SciPy, scikit-learn, joblib and threadpoolctl. The clean installation used Matplotlib 3.11.2, seaborn 0.13.2, requests 2.34.2, Beautiful Soup 4.15.0, pytest 9.2.0 and Streamlit 1.69.0. Only the six handover dependencies are pinned.

## Scope

- **Stage 1 (7 Languages):** English, Hindi (Devanagari), Romanized Hindi, Hinglish, Punjabi (Gurmukhi), Romanized Punjabi, Punjabi-English
- **Stage 2 (8 Departments):** Academics, Examination, Placement, Finance, Hostel & Maintenance, Mess & Food Services, IT Services, Library
- **Stage 3 (Confidence Policy):** Maximum probability, top-two margin, entropy and optional ML/DNN disagreement determine routing or clarification. Ten-bin ECE measures calibration across examples.
- **Pure-NumPy Constraint:** `src/nn/` imports only `numpy` and Python stdlib (enforced by AST tests in `tests/test_nn.py` and `tests/test_phase3.py`)

---

## Selected results on the held-out partitions

| Task | Model | Test Acc | Test Macro F1 | ROC-AUC | ECE (10-bin) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Language ID (`n=12,639`) | `LinearSVC_C1` (`hybrid` 40k) | **0.9739** | **0.9695** | 0.9992 | 0.0211 |
| Language ID (`n=12,639`) | Pure-NumPy DNN (`hybrid_svd` 128d) | 0.9724 | 0.9661 | 0.9993 | **0.0051** |
| Grievance (`n=555`, unseen topics) | `V3 Prob Fusion LinearSVC` (x-task) | **0.5045** | **0.4910** | **0.7964** | 0.1273 |
| Grievance (`n=555`, unseen topics) | Pure-NumPy DNN (`char_tfidf` 9,685d) | 0.4667 | 0.4514 | 0.7914 | **0.0745** |

- **Corpus C robustness (`n=1,197` test variants):** On `rule_covered` (`n=80`), predicted Hard Routing recovered `79/80` (`98.75%`) exact text (`80/80` Oracle) and restored `100.0%` prediction consistency with clean parents. Both models also repeated 45 parent errors on these 80 variants.
- **Disclosures:** All `grievance` rows are synthetic (`is_synthetic=True`, `human_verified=False`) with zero scenario-topic overlap across splits; `language` has 22.7:1 imbalance (`English` vs `Hinglish`) and source confounding across public corpora.

---

## Repository Structure

```text
samvaad/
|-- app/demo.py                        # Local Streamlit demo (Student & Research views)
|-- docs/                              # Blueprint, survey kit, annotation guide, handover README
|-- notebooks/
|   |-- collection & preprocessing/    # 15 Tasks 1-3 notebooks (01 to 14, incl. 11B)
|   |-- 02_ml_baselines.ipynb          # Executed Task 4/9 ML baselines notebook
|   `-- 03_dnn_scratch.ipynb           # Executed Tasks 5-9 pure-NumPy DNN notebook
|-- report/                            # Final UCS551 project report
|-- results/
|   |-- tables/                        # All verified CSV/JSON result tables
|   |-- figures/                       # All generated plots and confusion matrices
|   `-- models/                        # Model metadata JSONs (.npz/.joblib kept local)
|-- scripts/                           # Portable end-to-end experiment runner scripts
|-- src/
|   |-- data_loader.py                 # Bundle loader with group/ID leakage checks
|   |-- nlp/                           # Normalization, feature extraction, reduction
|   |-- nn/                            # Pure-NumPy DNN, MultiTaskDNN, 6 optimizers, tuning
|   |-- ml/                            # ML baselines, routing/MoE, Stage-3 confidence policy
|   `-- eval/                          # Metrics and matplotlib plotting helpers
|-- tests/                             # pytest checks (incl. gradchecks & AST guards)
|-- requirements.txt                   # Core environment dependencies
`-- requirements-handover.txt          # Preprocessing handover dependencies
```

---

## Source verification

See [source records and offline replay](docs/SOURCES.md) before running collection or preparing a submission.
Run `python collection/restore_sources.py --include-merge` to check all seven preparation inputs and both original merge sources. The [source review](docs/CONTACT_REVIEW.md) describes the remaining privacy checks before sharing.

Run `python collection/verify_synthetic.py` against the originals and corrected replay to trace the [synthetic batches](docs/SYNTHETIC_PROVENANCE.md). Run `python collection/verify_generation.py` to reproduce both recovered batches against the private originals. The older 200-row import has no recovered generator. The [annotation guide](docs/ANNOTATION_GUIDE.md) documents provisional labels and the planned review.
Missing files fail verification. The model-ready handover alone supports inference and experiments on frozen features.
Keep the original inputs private and separate from any reviewed submission copy.

## Optional experiment reruns and checks

In the same Python environment, `python -m pytest tests -q` runs the project tests. The two model notebooks can be run independently of these extra checks.

For the matched χ² diagnostic and the two training-only grids, run `python scripts/run_training_cv.py`. The script updates only `chi2_matched_train_cv.csv` and `grouped_train_cv.csv`.

For a full validation replay, use a separate working copy. These scripts write result tables and can replace fitted models. Read `*_dnn_regularization_by_epoch.csv` for checkpoint-aligned scores. For the grievance SVD trials, use `grievance_dnn_tuning_by_epoch.csv`. The earlier tuning and regularization tables are historical.

```bash
python scripts/run_grievance_ml_val.py
python scripts/run_grievance_dnn_val.py
python scripts/run_grievance_dnn_char_val.py
python scripts/run_language_ml_val.py
python scripts/run_language_dnn_val.py
python scripts/run_integration_stage3_val.py
python scripts/run_dnn_ablations_extra.py
```

## Test appendix and verification

Open the [offline matrix viewer](report/test_confusion_matrices.html) to switch tasks, scopes, models and row percentages. The [index](results/tables/test_matrix_index.csv) contains replay metrics, original values and timing scope. The [counts](results/tables/test_confusion_counts.csv) include all zero cells. Match on `task`, `scope` and `model`. The language batch-GD row differs slightly from the earlier table. See section 7.3 of the [report](report/SAMVAAD_Project_Report.md).

With the handover present, run `python scripts/build_test_appendix.py` to verify the saved matrices against the class order, test supports and recorded scores. This read-only check does no fitting. It recomputes hard-label scores. Probability-based AUC cannot be recovered from counts.

For an optional reporting replay, use fresh output folders. These commands access the held-out labels. They leave the original tables, figures and fitted models in place. The rubric run adds fixed GaussianNB controls on float64 hybrid SVD features. Both runners save labeled count JSON files for building a separate appendix.

```bash
python scripts/run_final_test_once.py --evidence-dir replay-private/final-counts
python scripts/run_rubric_test_table.py --evidence-dir replay-private/rubric-counts
python scripts/build_test_appendix.py --rubric replay-private/rubric-counts --final replay-private/final-counts --output replay-private/appendix
```

Without `--evidence-dir`, both runners overwrite historical outputs. The final runner also replaces fitted sklearn models and writes example traces. Use that mode only in a separate working copy.

Launch the local demo (uses saved model checkpoints in `results/models/` and frozen transformers in `handover/`):

```bash
python -m streamlit run app/demo.py
```

Note: Large binary checkpoints (`*.npz`, `*.joblib`), raw/processed CSV matrices, and `/handover/` are excluded from Git via `.gitignore`.
