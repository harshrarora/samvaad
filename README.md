# SAMVAAD — System for Multilingual Grievance Analysis and Intelligent Routing

**UCS551: Conversational AI: Accelerated Data Science**

A multi-stage, language-aware classification framework for multilingual and code-mixed university grievance routing using statistical feature representations and neural networks implemented from scratch in NumPy.

---

## Scope

- **Languages (Stage 1):** English, Hindi (Devanagari), Romanized Hindi, Hinglish, Punjabi (Gurmukhi), Romanized Punjabi, Punjabi-English Mixed
- **Departments (Stage 2):** Academics, Examination, Placement, Finance, Hostel & Maintenance, Mess & Food Services, IT Services, Library
- **Docs:** See [docs/SAMVAAD-Team-Blueprint.pdf](docs/SAMVAAD-Team-Blueprint.pdf) and [docs/SAMVAAD-Survey-Kit.txt](docs/SAMVAAD-Survey-Kit.txt)

---

## Repository Structure

```text
SAMVAAD/
├── collection/        # Data collection, form export parsers, PII scrubbing
├── data/
│   ├── raw/           # Raw datasets (CSV/JSON gitignored by default)
│   ├── processed/     # Cleaned, annotated splits
│   └── lexicon/       # Canonical lexicons and negation lists
├── docs/              # Blueprint, survey kit, annotation guide
├── src/
│   ├── nlp/           # Preprocessing, normalization, BoW/TF-IDF, PPMI, SVD
│   ├── nn/            # From-scratch NumPy DNN, optimizers, regularization
│   ├── ml/            # Traditional ML baselines and routing pipelines
│   └── eval/          # Evaluation metrics, error analysis, plots
├── notebooks/         # Preprocessing, ML, and DNN notebooks
├── results/           # Experiment logs, tables, figures
├── tests/             # Unit and verification tests
├── app/               # Demo interface
└── report/            # Final project report
```

---

## Setup

```bash
pip install -r requirements.txt
```
