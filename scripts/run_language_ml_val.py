"""Real Experiment Run 2A (VAL ONLY): Language ID ML Baselines (7 classes).

Dataset: train=41,079, val=9,481 (22.7:1 imbalance: English=535 vs Hinglish=12,162 train).
Primary metric: Macro F1. Also logs per-class English F1 and Punjabi 3-form Macro F1.
Does NOT touch test split.

Note on compute budget:
- All 6 models (4 mandatory + LogisticRegression + calibrated LinearSVC) run on
  compact dense representations: hybrid/svd (128d), statistical/pca (8d), statistical/lda (6d).
- High-dim sparse matrices (bow 15k, word_tfidf 15k, char_tfidf 25k, hybrid 40k) run
  MultinomialNB, DecisionTree (depth-capped for tractability), RandomForest (depth-capped),
  LogisticRegression, and calibrated LinearSVC (plus class_weight='balanced' comparison).
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data_loader import load_handover_bundle
from src.eval import (
    evaluate_predictions,
    plot_class_distribution,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_timing_comparison,
)

HANDOVER = REPO_ROOT / "handover"
TABLES = REPO_ROOT / "results" / "tables"
FIGS = REPO_ROOT / "results" / "figures"
SEED = 42

# Load once for labels and class distribution
b_meta = load_handover_bundle(HANDOVER, task="language", representation="hybrid", reduction="svd")
class_names = b_meta.class_names
y_train = b_meta.y_train
y_val = b_meta.y_val

eng_idx = class_names.index("English")
pa_indices = [
    class_names.index("Punjabi"),
    class_names.index("Romanized Punjabi"),
    class_names.index("Punjabi-English"),
]

counts_tr = {name: int(np.sum(y_train == i)) for i, name in enumerate(class_names)}
plot_class_distribution(
    counts_tr,
    title="Language ID Train Split Class Distribution (n=41,079, 22.7:1 imbalance)",
    save_path=FIGS / "language_class_dist.png",
)

print(f"=== LANGUAGE ID ML BASELINES (VAL ONLY) | train={len(y_train)}, val={len(y_val)}, classes={len(class_names)} ===")
print(f"Train counts: {counts_tr}")


def eval_and_log(rep_name, feature_dim, model_name, clf, X_tr, X_va, y_tr, y_va):
    t0 = time.perf_counter()
    clf.fit(X_tr, y_tr)
    train_sec = time.perf_counter() - t0
    t1 = time.perf_counter()
    probs = clf.predict_proba(X_va)
    inf_sec = time.perf_counter() - t1
    preds = np.argmax(probs, axis=1)
    ev = evaluate_predictions(y_va, preds, probs, class_names)
    per_class_f1 = f1_score(y_va, preds, labels=list(range(len(class_names))), average=None, zero_division=0)
    row = {
        "representation": rep_name,
        "feature_dim": int(feature_dim),
        "model": model_name,
        "val_accuracy": round(ev["accuracy"], 4),
        "val_macro_precision": round(ev["macro_precision"], 4),
        "val_macro_recall": round(ev["macro_recall"], 4),
        "val_macro_f1": round(ev["macro_f1"], 4),
        "val_weighted_f1": round(ev["weighted_f1"], 4),
        "val_english_f1": round(float(per_class_f1[eng_idx]), 4),
        "val_punjabi_3way_f1": round(float(np.mean(per_class_f1[pa_indices])), 4),
        "val_roc_auc_ovr": round(float(ev["roc_auc_ovr_macro"]), 4) if ev["roc_auc_ovr_macro"] is not None else None,
        "train_sec": round(train_sec, 3),
        "inf_sec": round(inf_sec, 5),
    }
    auc_str = f"{row['val_roc_auc_ovr']:.4f}" if row["val_roc_auc_ovr"] is not None else "None"
    print(
        f"  {rep_name:16s} | {model_name:24s} | acc={row['val_accuracy']:.4f} "
        f"macro_f1={row['val_macro_f1']:.4f} eng_f1={row['val_english_f1']:.4f} "
        f"pa3_f1={row['val_punjabi_3way_f1']:.4f} auc={auc_str} "
        f"t={row['train_sec']:.2f}s"
    )
    return row, ev


def build_models_for_rep(is_dense_signed: bool, include_knn: bool):
    models = []
    if is_dense_signed:
        models.append(("GaussianNB", GaussianNB()))
    else:
        models.append(("MultinomialNB_a0.1", MultinomialNB(alpha=0.1)))
        models.append(("MultinomialNB_a1.0", MultinomialNB(alpha=1.0)))

    if include_knn:
        metric = "euclidean" if is_dense_signed else "cosine"
        models.append((f"KNN_k5_{metric}", KNeighborsClassifier(n_neighbors=5, metric=metric, weights="distance", n_jobs=-1)))

    models.append(("DecisionTree_d25", DecisionTreeClassifier(criterion="gini", max_depth=25, min_samples_leaf=2, random_state=SEED)))
    models.append(("RandomForest_100_d25", RandomForestClassifier(n_estimators=100, max_depth=25, max_features="sqrt", n_jobs=-1, random_state=SEED)))
    models.append(("LogReg_C1", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)))
    models.append(("LogReg_C1_bal", LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=SEED)))
    models.append(("LinearSVC_C1", CalibratedClassifierCV(LinearSVC(C=1.0, max_iter=3000, random_state=SEED), cv=3)))
    models.append(("LinearSVC_C1_bal", CalibratedClassifierCV(LinearSVC(C=1.0, max_iter=3000, class_weight="balanced", random_state=SEED), cv=3)))
    return models


specs = [
    ("statistical_lda", "statistical", "lda", True, True),
    ("statistical_pca", "statistical", "pca", True, True),
    ("hybrid_svd", "hybrid", "svd", True, True),
    ("bow", "bow", None, False, False),
    ("word_tfidf", "word_tfidf", None, False, False),
    ("char_tfidf", "char_tfidf", None, False, False),
    ("hybrid", "hybrid", None, False, False),
]

rows = []
best_f1 = -1.0
best_label = None
best_ev = None

for rep_name, rep, red, is_dense_signed, include_knn in specs:
    print(f"\n--- Representation: {rep_name} ---")
    b = load_handover_bundle(HANDOVER, task="language", representation=rep, reduction=red)
    X_tr = b.X_train
    X_va = b.X_val
    # Float32 saves memory/speeds up SVD/dense models cleanly
    if is_dense_signed:
        X_tr = np.asarray(X_tr, dtype=np.float64)
        X_va = np.asarray(X_va, dtype=np.float64)
    for model_name, clf in build_models_for_rep(is_dense_signed, include_knn):
        row, ev = eval_and_log(rep_name, X_tr.shape[1], model_name, clf, X_tr, X_va, y_train, y_val)
        rows.append(row)
        if row["val_macro_f1"] > best_f1:
            best_f1 = row["val_macro_f1"]
            best_label = f"{rep_name} | {model_name}"
            best_ev = ev

df = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False).reset_index(drop=True)
df.to_csv(TABLES / "language_ml_val_all_reps.csv", index=False)

# Plot best per representation
best_per_rep = df.groupby("representation", as_index=False).first().sort_values("val_macro_f1", ascending=True)
plot_model_comparison(
    {f"{r.representation} ({r.model})": float(r.val_macro_f1) for r in best_per_rep.itertuples()},
    metric_name="Val Macro F1",
    title="Language ID (val): Best ML Model per Representation",
    save_path=FIGS / "language_ml_comparison.png",
)

# Plot top-10 timing comparison
top10 = df.head(10)
plot_timing_comparison(
    {f"{r.representation[:8]}|{r.model[:14]}": float(r.train_sec) for r in top10.itertuples()},
    {f"{r.representation[:8]}|{r.model[:14]}": float(r.inf_sec) for r in top10.itertuples()},
    title="Language ID (val): Train vs Inference Time (Top 10 by Macro F1)",
    save_path=FIGS / "language_ml_timing.png",
)

# Best confusion matrix
plot_confusion_matrix(
    best_ev["confusion_matrix"],
    class_names,
    title=f"Language ID Best ML (val): {best_label}",
    save_path=FIGS / "language_ml_best_cm.png",
)

# Save per-class report JSON for the best model
(TABLES / "language_ml_best_report.json").write_text(
    json.dumps(
        {
            "best_label": best_label,
            "val_accuracy": best_ev["accuracy"],
            "val_macro_f1": best_ev["macro_f1"],
            "val_weighted_f1": best_ev["weighted_f1"],
            "val_roc_auc_ovr_macro": best_ev["roc_auc_ovr_macro"],
            "classification_report": best_ev["classification_report"],
        },
        indent=2,
    ),
    encoding="utf-8",
)

print(f"\nBEST LANGUAGE ML (val): {best_label} | acc={best_ev['accuracy']:.4f} macro_f1={best_ev['macro_f1']:.4f} auc={best_ev['roc_auc_ovr_macro']:.4f}")
print("Saved language_ml_val_all_reps.csv, language_ml_best_report.json, and 4 plots.")
