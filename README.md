# SAMVAAD - System for Multilingual Grievance Analysis and Intelligent Routing

**UCS551: Conversational AI: Accelerated Data Science**

A multi-stage, language-aware classification pipeline for multilingual and code-mixed university grievance routing using statistical/NLP feature representations, traditional ML baselines, and neural networks implemented strictly from scratch in NumPy.

---

## Scope

- **Stage 1 (7 Languages):** English, Hindi (Devanagari), Romanized Hindi, Hinglish, Punjabi (Gurmukhi), Romanized Punjabi, Punjabi-English
- **Stage 2 (8 Departments):** Academics, Examination, Placement, Finance, Hostel & Maintenance, Mess & Food Services, IT Services, Library
- **Stage 3 (Confidence Policy):** Max probability, top-2 margin, base-2 Shannon entropy, 10-bin ECE calibration, and ML-vs-DNN disagreement for selective routing (`auto_route` vs `clarify`)
- **Pure-NumPy Constraint:** `src/nn/` imports only `numpy` and Python stdlib (enforced by AST tests in `tests/test_nn.py` and `tests/test_phase3.py`)

---

## Key Verified Test Results (Single Frozen Evaluation)

| Task | Model | Test Acc | Test Macro F1 | ROC-AUC | ECE (10-bin) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Language ID (`n=12,639`) | `LinearSVC_C1` (`hybrid` 40k) | **0.9739** | **0.9695** | 0.9992 | 0.0211 |
| Language ID (`n=12,639`) | Pure-NumPy DNN (`hybrid_svd` 128d) | 0.9724 | 0.9661 | 0.9993 | **0.0051** |
| Grievance (`n=555`, unseen topics) | `V3 Prob Fusion LinearSVC` (x-task) | **0.5045** | **0.4910** | **0.7964** | 0.1273 |
| Grievance (`n=555`, unseen topics) | Pure-NumPy DNN (`char_tfidf` 9,685d) | 0.4667 | 0.4514 | 0.7914 | **0.0745** |

- **Corpus C robustness (`n=1,197` test variants):** On `rule_covered` (`n=80`), predicted Hard Routing recovered `79/80` (`98.75%`) exact text (`80/80` Oracle) and restored `100.0%` prediction consistency with clean parents.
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
|-- tests/                             # 52 pytest checks (incl. gradchecks & AST guards)
|-- requirements.txt                   # Core environment dependencies
`-- requirements-handover.txt          # Preprocessing handover dependencies
```

---

## Setup & Reproduction

```bash
pip install -r requirements.txt
pytest tests -q
```

Place the extracted model-ready handover bundle under `handover/data/processed/`, then run:

```bash
python scripts/run_grievance_ml_val.py
python scripts/run_grievance_dnn_val.py
python scripts/run_grievance_dnn_char_val.py
python scripts/run_language_ml_val.py
python scripts/run_language_dnn_val.py
python scripts/run_integration_stage3_val.py
python scripts/run_final_test_once.py
python scripts/run_rubric_test_table.py
python scripts/run_dnn_ablations_extra.py
```

Launch the local demo (uses saved model checkpoints in `results/models/` and frozen transformers in `handover/`):

```bash
streamlit run app/demo.py
```

Note: Large binary checkpoints (`*.npz`, `*.joblib`), raw/processed CSV matrices, and `/handover/` are excluded from Git via `.gitignore`.
