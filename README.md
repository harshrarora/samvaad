# SAMVAAD — System for Multilingual Grievance Analysis and Intelligent Routing

> **A Multi-Stage Language-Aware Classification Framework for Multilingual and Code-Mixed University Grievance Routing Using Statistical Feature Representations and Neural Networks Implemented from Scratch** *(UCS551: Conversational AI: Accelerated Data Science)*

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](#)
[![Core Engine: Pure NumPy](https://img.shields.io/badge/DNN%20Engine-Pure%20NumPy%20(Zero%20Autograd)-0f766e.svg)](#)
[![Status: Active Sprint](https://img.shields.io/badge/Milestone-Dec%2031%20Submission-b45309.svg)](#)

---

## Core Research Question

**Does explicitly identifying the language and code-mixed structure of an incoming grievance before semantic processing improve downstream department classification accuracy, robustness, and operational reliability — or does Stage-1 error propagation hurt?**

Rather than treating informal multilingual university complaints as a black-box single-stage NLP task, **SAMVAAD** breaks the problem into a controlled, mathematically verifiable investigation across **7 language forms**, **8 university departments**, **6 integration architectures** (+ Oracle diagnostic), and **9 interconnected research questions**.

---

## Supported Scope

- **7 Mandatory Language Categories (`Stage 1`):**
  `English` · `Hindi (Devanagari)` · `Romanized Hindi` · `Hinglish (Hindi-English)` · `Punjabi (Gurmukhi)` · `Romanized Punjabi` · `Punjabi-English Mixed (Punglish)` *(plus multi-label script/presence decomposition)*
- **8 University Departments (`Stage 2`):**
  `Academics` · `Examination` · `Placement` · `Finance` · `Hostel & Maintenance` · `Mess & Food Services` · `IT Services` · `Library`
- **Confidence-Aware Routing (`Stage 3`):**
  Entropy, margin, and probability-calibration checks flag ambiguous inputs (e.g., *"mera portal kaam nahi kar raha"*) for clarification instead of misrouting blindly.

---

## Architectural Variants Evaluated

| Variant | Pipeline | Key Research Purpose |
|---|---|---|
| **1. Language-Agnostic** | Raw text $\rightarrow$ Universal TF-IDF $\rightarrow$ Dept | Baseline single-stage model |
| **2. Hard Routing** | Stage-1 LID $\rightarrow$ Language-aware preprocessing $\rightarrow$ Dept | Measures specialized normalization vs. error propagation |
| **3. Probability Fusion** | Out-of-fold `[X_text \|\| P_lang]` $\rightarrow$ Dept | Preserves Stage-1 uncertainty without train leakage |
| **4. Specialist Experts** | Separate Dept classifiers per language family | Tests subgroup specialization vs. sample scarcity |
| **5. Soft Mixture of Experts** | $P(D\mid x) = \sum_l P(D\mid x,l)\,P(l\mid x)$ | Weighted multi-expert routing for code-mixed inputs |
| **6. Multi-Task NumPy DNN** | Shared hidden trunk + dual softmax heads ($\lambda \mathcal{L}_{\text{lang}} + (1-\lambda)\mathcal{L}_{\text{dept}}$) | Joint shared representation learning & summed backprop |
| **Oracle Diagnostic** | Ground-truth language $\rightarrow$ Stage 2 | Quantifies theoretical upper bound vs. Stage-1 error cost |

---

## Pure-NumPy Deep Learning & Systems Core (`src/nn/`)

Built **100% from scratch in NumPy** (zero PyTorch, TensorFlow, JAX, autograd, or `MLPClassifier`):
- Configurable `[n_0, n_1, ..., n_L]` architecture + Multi-Task Dual-Head extension
- Initializers: `Random`, `Xavier`, `He`
- Activations: `Sigmoid`, `Tanh`, `ReLU`, `Leaky ReLU`, `Softmax`
- Optimizers (controlled fair-start comparison): `Batch GD`, `SGD`, `Mini-Batch GD`, `Momentum`, `RMSProp`, `Adam`
- Regularization: `L1`, `L2 Weight Decay`, `Inverted Dropout`, `Early Stopping`
- Verification: Finite-difference **Numerical Gradient Checking (`< 1e-7`)** + `float64` vs. `float32` inference profiling

---

## Repository Structure (Mapped to UCS551 Deliverables)

```text
SAMVAAD/
├── collection/        # [03] Form A/B export parsers, PII scrubber, 7x8 coverage auditor, Dakshina helpers
├── data/
│   ├── raw/           # [01] Permitted original submissions & provenance (raw PII gitignored)
│   ├── processed/     # [02] Cleaned, dual-labeled, grouped Train/Val/Test partitions
│   └── lexicon/       # Canonical Romanized Hindi/Punjabi dictionaries & negation preservation lists
├── src/
│   ├── nlp/           # Script detection, negation-safe normalizer, Levenshtein, BoW/TF-IDF, PPMI+SVD
│   ├── nn/            # [07] Modular NumPy DNN, 6 optimizers, regularizers, Multi-Task head, grad_check
│   ├── ml/            # KNN, Decision Tree, Random Forest, Naive Bayes, LogReg, SVM, OOF & MoE routing
│   └── eval/          # Metrics, calibration/entropy, latency benchmarks, error analysis, Section 5 plots
├── notebooks/         # [04, 05, 06] Preprocessing/EDA, Traditional ML, and Scratch DNN presentation notebooks
├── results/           # [08] Run logs, ablation tables, mandatory plots, latency comparisons
├── app/               # Live interactive Grievance Analysis + Research Mode demonstration
├── tests/             # Unit tests (gradient check, split leakage audit, negation safety)
├── docs/              # Blueprint, Survey Kit, and Annotation Policy
└── report/            # [09] Final Methodology, Experiments & Comparative Analysis Report
```

---

## Team Ownership

1. **Member 1 — Multilingual NLP, Collection & Language ID:** Survey ingestion, `7×8` tracking, Punjabi reviewer adjudication, script detection, negation-preserving normalizer, character/statistical features, Stage-1 LID, linguistic robustness stress set.
2. **Member 2 — Numerical Deep Learning Framework (`src/nn/`):** Configurable NumPy DNN, manual backprop, gradient checking, all 6 optimizers, regularization, custom hyperparameter search, Multi-Task dual-head extension, `float32`/`float64` profiling.
3. **Member 3 — Semantics, Multi-Stage Routing & Live Demo:** Department taxonomy, PPMI + Truncated SVD, Chi2/MI/PCA/ANOVA ablations, ML baselines, Hard/OOF-Fusion/MoE/Oracle integration, confidence/entropy clarification, interactive demo & final report.

---

## Quickstart

```bash
pip install -r requirements.txt
pytest tests/
```
