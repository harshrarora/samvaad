"""Task 9 Complete Comparison Tables on the Same Independent Test Set + Chi2 Control.

Strictly reporting-only (zero tuning or winner re-selection on test):
  1. Grievance (test=555):
     - All 4 mandatory ML models (KNN, DecisionTree, RandomForest, MultinomialNB)
       plus LogisticRegression and calibrated LinearSVC on char_tfidf (9,685d).
     - All 6 pure-NumPy DNN optimizers from identical initial weights on
       hybrid_svd (128d) + frozen best pure-NumPy DNN (char_tfidf 9,685d & svd 128d).
     - In-fold SelectKBest(chi2, k=512) leakage-free control on hybrid (11,977d)
       vs exported full-train-fit hybrid_chi2 to verify the inner-CV inflation fix.
  2. Language ID (test=12,639):
     - Mandatory ML models (KNN on hybrid_svd 128d; DecisionTree, RandomForest,
       MultinomialNB on hybrid 40k) + LogisticRegression + calibrated LinearSVC.
     - All 6 pure-NumPy DNN optimizers from identical initial weights on
       hybrid_svd (128d) + frozen best pure-NumPy DNN (hybrid_svd 128d).
  3. Unified ML vs DNN test-set figures for both tasks.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data_loader import load_handover_bundle
from src.eval import evaluate_predictions, plot_model_comparison
from src.nn import (
    NeuralNetwork,
    SUPPORTED_OPTIMIZERS,
    copy_parameters,
    initialize_parameters,
)

HANDOVER = REPO_ROOT / "handover"
TABLES = REPO_ROOT / "results" / "tables"
FIGS = REPO_ROOT / "results" / "figures"
MODELS = REPO_ROOT / "results" / "models"
SEED = 42


def eval_sklearn(model_name: str, rep_name: str, clf, X_tr, y_tr, X_te, y_te, class_names):
    t0 = time.perf_counter()
    clf.fit(X_tr, y_tr)
    train_sec = time.perf_counter() - t0
    t1 = time.perf_counter()
    probs = clf.predict_proba(X_te)
    inf_sec = time.perf_counter() - t1
    preds = np.argmax(probs, axis=1)
    ev = evaluate_predictions(y_te, preds, probs, class_names)
    return {
        "model": model_name,
        "representation": rep_name,
        "test_accuracy": round(ev["accuracy"], 4),
        "test_macro_precision": round(ev["macro_precision"], 4),
        "test_macro_recall": round(ev["macro_recall"], 4),
        "test_macro_f1": round(ev["macro_f1"], 4),
        "test_weighted_f1": round(ev["weighted_f1"], 4),
        "test_roc_auc_ovr": round(float(ev["roc_auc_ovr_macro"]), 4) if ev["roc_auc_ovr_macro"] is not None else None,
        "train_sec": round(train_sec, 3),
        "inf_sec": round(inf_sec, 5),
    }


def eval_dnn_opt(opt_name, lr, epochs, batch_size, base_dims, base_params, X_tr, y_tr, X_te, y_te, class_names, dtype=np.float64):
    m = NeuralNetwork(
        base_dims,
        ["relu", "relu", "softmax"],
        optimizer=opt_name,
        learning_rate=lr,
        seed=SEED,
        dtype=dtype,
        class_names=class_names,
        initial_parameters=copy_parameters(base_params),
    )
    t0 = time.perf_counter()
    m.fit(X_tr, y_tr, epochs=epochs, batch_size=batch_size, eval_batch_size=2048)
    train_sec = time.perf_counter() - t0
    t1 = time.perf_counter()
    probs = m.predict_proba(X_te, batch_size=1024)
    inf_sec = time.perf_counter() - t1
    preds = np.argmax(probs, axis=1)
    ev = evaluate_predictions(y_te, preds, probs, class_names)
    return {
        "model": f"DNN - {opt_name}",
        "representation": f"hybrid_svd ({X_tr.shape[1]}d)",
        "test_accuracy": round(ev["accuracy"], 4),
        "test_macro_precision": round(ev["macro_precision"], 4),
        "test_macro_recall": round(ev["macro_recall"], 4),
        "test_macro_f1": round(ev["macro_f1"], 4),
        "test_weighted_f1": round(ev["weighted_f1"], 4),
        "test_roc_auc_ovr": round(float(ev["roc_auc_ovr_macro"]), 4) if ev["roc_auc_ovr_macro"] is not None else None,
        "train_sec": round(train_sec, 3),
        "inf_sec": round(inf_sec, 5),
    }


# ==============================================================================
# 1. GRIEVANCE TASK 9 TABLE (test=555)
# ==============================================================================
print("=== GRIEVANCE TASK 9 COMPLETE TEST TABLE (n=555) ===")
b_gc = load_handover_bundle(HANDOVER, task="grievance", representation="char_tfidf", reduction=None)
b_gs = load_handover_bundle(HANDOVER, task="grievance", representation="hybrid", reduction="svd")

g_rows = []
g_ml_specs = [
    ("KNN (cosine, k=3)", "char_tfidf (9685d)", KNeighborsClassifier(n_neighbors=3, metric="cosine", weights="distance")),
    ("Decision Tree", "char_tfidf (9685d)", DecisionTreeClassifier(criterion="gini", max_depth=None, min_samples_leaf=1, random_state=SEED)),
    ("Random Forest", "char_tfidf (9685d)", RandomForestClassifier(n_estimators=200, max_depth=None, max_features="sqrt", n_jobs=-1, random_state=SEED)),
    ("Naive Bayes (MultinomialNB)", "char_tfidf (9685d)", MultinomialNB(alpha=0.1)),
    ("Logistic Regression", "char_tfidf (9685d)", LogisticRegression(C=5.0, max_iter=1000, random_state=SEED)),
    ("SVM (Calibrated LinearSVC)", "char_tfidf (9685d)", CalibratedClassifierCV(LinearSVC(C=5.0, max_iter=3000, random_state=SEED), cv=3)),
]
for mname, rep, clf in g_ml_specs:
    row = eval_sklearn(mname, rep, clf, b_gc.X_train, b_gc.y_train, b_gc.X_test, b_gc.y_test, b_gc.class_names)
    g_rows.append(row)
    print(f"  {row['model']:30s} | acc={row['test_accuracy']:.4f} f1={row['test_macro_f1']:.4f} auc={row['test_roc_auc_ovr']:.4f} t={row['train_sec']:.2f}s")

# 6 DNN optimizers from identical weights on hybrid_svd (128d)
g_dims = [b_gs.X_train.shape[1], 64, 32, len(b_gs.class_names)]
g_base_params = initialize_parameters(g_dims, method="he", seed=SEED, dtype=np.float64)
g_lr_map = {"batch_gd": 0.2, "sgd": 0.005, "mini_batch_gd": 0.05, "momentum": 0.05, "rmsprop": 0.002, "adam": 0.005}
for opt_name in SUPPORTED_OPTIMIZERS:
    ep = 20 if opt_name == "sgd" else 50
    row = eval_dnn_opt(opt_name, g_lr_map[opt_name], ep, 32, g_dims, g_base_params, b_gs.X_train, b_gs.y_train, b_gs.X_test, b_gs.y_test, b_gs.class_names, dtype=np.float64)
    g_rows.append(row)
    print(f"  {row['model']:30s} | acc={row['test_accuracy']:.4f} f1={row['test_macro_f1']:.4f} auc={row['test_roc_auc_ovr']:.4f} t={row['train_sec']:.2f}s")

# Frozen best pure-NumPy DNN (char_tfidf 9685d)
best_g_dnn = NeuralNetwork.load(MODELS / "grievance_dnn_char_best")
t1 = time.perf_counter()
pg_d = best_g_dnn.predict_proba(b_gc.X_test)
inf_gd = time.perf_counter() - t1
ev_gd = evaluate_predictions(b_gc.y_test, np.argmax(pg_d, axis=1), pg_d, b_gc.class_names)
g_rows.append({
    "model": "DNN - Best (char_tfidf)",
    "representation": "char_tfidf (9685d)",
    "test_accuracy": round(ev_gd["accuracy"], 4),
    "test_macro_precision": round(ev_gd["macro_precision"], 4),
    "test_macro_recall": round(ev_gd["macro_recall"], 4),
    "test_macro_f1": round(ev_gd["macro_f1"], 4),
    "test_weighted_f1": round(ev_gd["weighted_f1"], 4),
    "test_roc_auc_ovr": round(float(ev_gd["roc_auc_ovr_macro"]), 4),
    "train_sec": 8.882,
    "inf_sec": round(inf_gd, 5),
})

df_g9 = pd.DataFrame(g_rows)
df_g9.to_csv(TABLES / "grievance_task9_test_table.csv", index=False)

# Unified ML vs DNN test plot (grievance)
plot_g = {r.model: float(r.test_macro_f1) for r in df_g9.sort_values("test_macro_f1", ascending=True).itertuples()}
plot_model_comparison(
    plot_g, metric_name="Test Macro F1",
    title="Grievance (Frozen Test, n=555): Complete ML vs Pure-NumPy DNN",
    save_path=FIGS / "grievance_test_ml_vs_dnn.png",
)

# ==============================================================================
# 2. IN-FOLD SelectKBest(chi2) LEAKAGE-FREE CONTROL (grievance hybrid 11,977d)
# ==============================================================================
print("\n=== IN-FOLD CHI2 LEAKAGE-FREE CONTROL (grievance hybrid) ===")
b_gh = load_handover_bundle(HANDOVER, task="grievance", representation="hybrid", reduction=None)
cv = StratifiedGroupKFold(n_splits=3)
chi_rows = []
for mname, est in (
    ("MultinomialNB", MultinomialNB(alpha=0.1)),
    ("LinearSVC", CalibratedClassifierCV(LinearSVC(C=1.0, max_iter=3000, random_state=SEED), cv=3)),
    ("RandomForest", RandomForestClassifier(n_estimators=200, max_features="sqrt", n_jobs=-1, random_state=SEED)),
):
    pipe = Pipeline([("chi2", SelectKBest(chi2, k=512)), ("clf", est)])
    cv_scores = []
    for tr_i, va_i in cv.split(b_gh.X_train, b_gh.y_train, b_gh.groups_train):
        pipe.fit(b_gh.X_train[tr_i], b_gh.y_train[tr_i])
        cv_scores.append(f1_score(b_gh.y_train[va_i], pipe.predict(b_gh.X_train[va_i]), average="macro", zero_division=0))
    pipe.fit(b_gh.X_train, b_gh.y_train)
    val_f1 = f1_score(b_gh.y_val, pipe.predict(b_gh.X_val), average="macro", zero_division=0)
    exported_cv = {"MultinomialNB": 0.6120, "LinearSVC": 0.6127, "RandomForest": 0.6182}[mname]
    exported_val = {"MultinomialNB": 0.2993, "LinearSVC": 0.2708, "RandomForest": 0.2867}[mname]
    row = {
        "model": mname,
        "exported_leaked_cv_f1": exported_cv,
        "exported_val_f1": exported_val,
        "in_fold_clean_cv_f1": round(float(np.mean(cv_scores)), 4),
        "in_fold_val_f1": round(float(val_f1), 4),
        "exported_gap": round(exported_cv - exported_val, 4),
        "in_fold_gap": round(float(np.mean(cv_scores)) - float(val_f1), 4),
    }
    chi_rows.append(row)
    print(f"  {mname:14s} | leaked_cv={row['exported_leaked_cv_f1']:.4f} vs clean_cv={row['in_fold_clean_cv_f1']:.4f} | val={row['in_fold_val_f1']:.4f} | gap {row['exported_gap']:.4f} -> {row['in_fold_gap']:.4f}")
pd.DataFrame(chi_rows).to_csv(TABLES / "chi2_leakage_control_val.csv", index=False)

# ==============================================================================
# 3. LANGUAGE ID TASK 9 TABLE (test=12,639)
# ==============================================================================
print("\n=== LANGUAGE ID TASK 9 COMPLETE TEST TABLE (n=12,639) ===")
b_lh = load_handover_bundle(HANDOVER, task="language", representation="hybrid", reduction=None)
b_ls = load_handover_bundle(HANDOVER, task="language", representation="hybrid", reduction="svd")

l_rows = []
l_ml_specs = [
    ("KNN (euclidean, k=5)", "hybrid_svd (128d)", KNeighborsClassifier(n_neighbors=5, metric="euclidean", weights="distance", n_jobs=-1), b_ls),
    ("Decision Tree (d=25)", "hybrid (40013d)", DecisionTreeClassifier(criterion="gini", max_depth=25, min_samples_leaf=2, random_state=SEED), b_lh),
    ("Random Forest (100, d=25)", "hybrid (40013d)", RandomForestClassifier(n_estimators=100, max_depth=25, max_features="sqrt", n_jobs=-1, random_state=SEED), b_lh),
    ("Naive Bayes (MultinomialNB)", "hybrid (40013d)", MultinomialNB(alpha=0.1), b_lh),
    ("Logistic Regression (bal)", "hybrid (40013d)", LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=SEED), b_lh),
    ("SVM (Calibrated LinearSVC)", "hybrid (40013d)", CalibratedClassifierCV(LinearSVC(C=1.0, max_iter=3000, random_state=SEED), cv=3), b_lh),
]
for mname, rep, clf, bdl in l_ml_specs:
    row = eval_sklearn(mname, rep, clf, bdl.X_train, bdl.y_train, bdl.X_test, bdl.y_test, bdl.class_names)
    l_rows.append(row)
    print(f"  {row['model']:30s} | acc={row['test_accuracy']:.4f} f1={row['test_macro_f1']:.4f} auc={row['test_roc_auc_ovr']:.4f} t={row['train_sec']:.2f}s")

X_l_tr32 = np.asarray(b_ls.X_train, dtype=np.float32)
X_l_te32 = np.asarray(b_ls.X_test, dtype=np.float32)
l_dims = [X_l_tr32.shape[1], 128, 64, len(b_ls.class_names)]
l_base_params = initialize_parameters(l_dims, method="he", seed=SEED, dtype=np.float32)
l_lr_map = {"batch_gd": 0.5, "sgd": 0.005, "mini_batch_gd": 0.1, "momentum": 0.05, "rmsprop": 0.002, "adam": 0.003}
for opt_name in SUPPORTED_OPTIMIZERS:
    ep = 1 if opt_name == "sgd" else 20
    row = eval_dnn_opt(opt_name, l_lr_map[opt_name], ep, 256, l_dims, l_base_params, X_l_tr32, b_ls.y_train, X_l_te32, b_ls.y_test, b_ls.class_names, dtype=np.float32)
    l_rows.append(row)
    print(f"  {row['model']:30s} | acc={row['test_accuracy']:.4f} f1={row['test_macro_f1']:.4f} auc={row['test_roc_auc_ovr']:.4f} t={row['train_sec']:.2f}s")

# Frozen best pure-NumPy DNN (hybrid_svd 128d)
best_l_dnn = NeuralNetwork.load(MODELS / "language_dnn_svd_best")
t1 = time.perf_counter()
pl_d = best_l_dnn.predict_proba(X_l_te32, batch_size=1024)
inf_ld = time.perf_counter() - t1
ev_ld = evaluate_predictions(b_ls.y_test, np.argmax(pl_d, axis=1), pl_d, b_ls.class_names)
l_rows.append({
    "model": "DNN - Best (hybrid_svd 128d)",
    "representation": "hybrid_svd (128d)",
    "test_accuracy": round(ev_ld["accuracy"], 4),
    "test_macro_precision": round(ev_ld["macro_precision"], 4),
    "test_macro_recall": round(ev_ld["macro_recall"], 4),
    "test_macro_f1": round(ev_ld["macro_f1"], 4),
    "test_weighted_f1": round(ev_ld["weighted_f1"], 4),
    "test_roc_auc_ovr": round(float(ev_ld["roc_auc_ovr_macro"]), 4),
    "train_sec": 8.574,
    "inf_sec": round(inf_ld, 5),
})

df_l9 = pd.DataFrame(l_rows)
df_l9.to_csv(TABLES / "language_task9_test_table.csv", index=False)

plot_l = {r.model: float(r.test_macro_f1) for r in df_l9.sort_values("test_macro_f1", ascending=True).itertuples()}
plot_model_comparison(
    plot_l, metric_name="Test Macro F1",
    title="Language ID (Frozen Test, n=12,639): Complete ML vs Pure-NumPy DNN",
    save_path=FIGS / "language_test_ml_vs_dnn.png",
)

print("\n=== ALL TASK 9 TABLES, CHI2 CONTROL, AND UNIFIED TEST PLOTS SAVED ===")
