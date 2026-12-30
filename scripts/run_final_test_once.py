"""Run 4A: FROZEN TEST EVALUATION + CORPUS C ROBUSTNESS (1,197 test variants).

Zero tuning or model re-selection on test.
Loads exact validation-selected checkpoints and thresholds from Runs 1-3, fits
frozen sklearn winners strictly on train, evaluates the held-out splits and saves final
tables/figures/error traces/artifacts (for app/demo.py).
"""

import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data_loader import load_handover_bundle
from src.eval import (
    evaluate_predictions,
    paired_error_summary,
    plot_confusion_matrix,
    plot_model_comparison,
)
from src.eval.evidence import check_order, evidence_directory, save_evidence
from src.ml.confidence import apply_confidence_policy, compute_calibration_ece
from src.ml.routing import (
    GroupedExpertRouter,
    fuse_text_and_lang_probs,
    group_language_probabilities,
    map_labels_to_groups,
)
from src.nlp.samvaad_features import transform_features
from src.nlp.samvaad_normalization import normalize_route, universal_text
from src.nn import MultiTaskDNN, NeuralNetwork, one_hot_encode

HANDOVER = REPO_ROOT / "handover"
PROC = HANDOVER / "data" / "processed"
TABLES = REPO_ROOT / "results" / "tables"
FIGS = REPO_ROOT / "results" / "figures"
MODELS = REPO_ROOT / "results" / "models"
SEED = 42
EVIDENCE = evidence_directory()
if EVIDENCE is not None:
    TABLES = FIGS = EVIDENCE

print("=== RUN 4A: FROZEN TEST EVALUATION & CORPUS C ROBUSTNESS ===")

label_map = json.loads((PROC / "label_map.json").read_text(encoding="utf-8"))
lang_names = [str(c) for c in label_map["language_order"]]
dept_names = [str(c) for c in label_map["department_order"]]
eng_idx = lang_names.index("English")
pa_indices = [
    lang_names.index("Punjabi"),
    lang_names.index("Romanized Punjabi"),
    lang_names.index("Punjabi-English"),
]

# Load frozen transformers
tf_lang = joblib.load(PROC / "features" / "language" / "full_transformers.joblib")
tf_griev = joblib.load(PROC / "features" / "grievance" / "full_transformers.joblib")

# ==============================================================================
# PART 1: LANGUAGE ID FROZEN TEST (n=12,639)
# ==============================================================================
print("\n--- PART 1: Language ID Frozen Test (n=12,639) ---")
b_lh = load_handover_bundle(HANDOVER, task="language", representation="hybrid", reduction=None)
b_ls = load_handover_bundle(HANDOVER, task="language", representation="hybrid", reduction="svd")

check_order(b_lh, b_ls)
lang_test_rows = []
lang_reports = {}

# 1a. Frozen ML winner: hybrid | LinearSVC_C1
t0 = time.perf_counter()
stage1_svc = CalibratedClassifierCV(LinearSVC(C=1.0, max_iter=3000, random_state=SEED), cv=3)
stage1_svc.fit(b_lh.X_train, b_lh.y_train)
tr_t = time.perf_counter() - t0
t1 = time.perf_counter()
p_l_svc = stage1_svc.predict_proba(b_lh.X_test)
inf_t = time.perf_counter() - t1
pred_l_svc = np.argmax(p_l_svc, axis=1)
ev_l_svc = evaluate_predictions(b_lh.y_test, pred_l_svc, p_l_svc, lang_names)
pf1 = f1_score(b_lh.y_test, pred_l_svc, labels=list(range(len(lang_names))), average=None, zero_division=0)
lang_test_rows.append({
    "model": "LinearSVC_C1 (hybrid 40k)",
    "test_accuracy": round(ev_l_svc["accuracy"], 4),
    "test_macro_f1": round(ev_l_svc["macro_f1"], 4),
    "test_weighted_f1": round(ev_l_svc["weighted_f1"], 4),
    "test_english_f1": round(float(pf1[eng_idx]), 4),
    "test_punjabi_3way_f1": round(float(np.mean(pf1[pa_indices])), 4),
    "test_roc_auc_ovr": round(float(ev_l_svc["roc_auc_ovr_macro"]), 4),
    "ece_10bin": round(compute_calibration_ece(b_lh.y_test, p_l_svc)["ece"], 4),
    "train_sec": round(tr_t, 3),
    "inf_sec": round(inf_t, 5),
})
lang_reports["LinearSVC_C1 (hybrid)"] = ev_l_svc["classification_report"]
if EVIDENCE is None:
    joblib.dump(stage1_svc, MODELS / "stage1_lang_linearsvc.joblib")

# 1b. Balanced control: hybrid | LogReg_C1_bal
t0 = time.perf_counter()
stage1_lr = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=SEED)
stage1_lr.fit(b_lh.X_train, b_lh.y_train)
tr_t = time.perf_counter() - t0
t1 = time.perf_counter()
p_l_lr = stage1_lr.predict_proba(b_lh.X_test)
inf_t = time.perf_counter() - t1
pred_l_lr = np.argmax(p_l_lr, axis=1)
ev_l_lr = evaluate_predictions(b_lh.y_test, pred_l_lr, p_l_lr, lang_names)
pf1 = f1_score(b_lh.y_test, pred_l_lr, labels=list(range(len(lang_names))), average=None, zero_division=0)
lang_test_rows.append({
    "model": "LogReg_C1_bal (hybrid 40k)",
    "test_accuracy": round(ev_l_lr["accuracy"], 4),
    "test_macro_f1": round(ev_l_lr["macro_f1"], 4),
    "test_weighted_f1": round(ev_l_lr["weighted_f1"], 4),
    "test_english_f1": round(float(pf1[eng_idx]), 4),
    "test_punjabi_3way_f1": round(float(np.mean(pf1[pa_indices])), 4),
    "test_roc_auc_ovr": round(float(ev_l_lr["roc_auc_ovr_macro"]), 4),
    "ece_10bin": round(compute_calibration_ece(b_lh.y_test, p_l_lr)["ece"], 4),
    "train_sec": round(tr_t, 3),
    "inf_sec": round(inf_t, 5),
})

# 1c. Dense ML control: hybrid_svd | LinearSVC_C1
t0 = time.perf_counter()
stage1_svd_svc = CalibratedClassifierCV(LinearSVC(C=1.0, max_iter=3000, random_state=SEED), cv=3)
stage1_svd_svc.fit(b_ls.X_train, b_ls.y_train)
tr_t = time.perf_counter() - t0
t1 = time.perf_counter()
p_l_ssvc = stage1_svd_svc.predict_proba(b_ls.X_test)
inf_t = time.perf_counter() - t1
pred_l_ssvc = np.argmax(p_l_ssvc, axis=1)
ev_l_ssvc = evaluate_predictions(b_ls.y_test, pred_l_ssvc, p_l_ssvc, lang_names)
pf1 = f1_score(b_ls.y_test, pred_l_ssvc, labels=list(range(len(lang_names))), average=None, zero_division=0)
lang_test_rows.append({
    "model": "LinearSVC_C1 (hybrid_svd 128d)",
    "test_accuracy": round(ev_l_ssvc["accuracy"], 4),
    "test_macro_f1": round(ev_l_ssvc["macro_f1"], 4),
    "test_weighted_f1": round(ev_l_ssvc["weighted_f1"], 4),
    "test_english_f1": round(float(pf1[eng_idx]), 4),
    "test_punjabi_3way_f1": round(float(np.mean(pf1[pa_indices])), 4),
    "test_roc_auc_ovr": round(float(ev_l_ssvc["roc_auc_ovr_macro"]), 4),
    "ece_10bin": round(compute_calibration_ece(b_ls.y_test, p_l_ssvc)["ece"], 4),
    "train_sec": round(tr_t, 3),
    "inf_sec": round(inf_t, 5),
})

# 1d. Frozen Pure-NumPy DNN winner: language_dnn_svd_best
lang_dnn = NeuralNetwork.load(MODELS / "language_dnn_svd_best")
X_l_te32 = np.asarray(b_ls.X_test, dtype=np.float32)
t1 = time.perf_counter()
p_l_dnn = lang_dnn.predict_proba(X_l_te32, batch_size=1024)
inf_t = time.perf_counter() - t1
pred_l_dnn = np.argmax(p_l_dnn, axis=1)
ev_l_dnn = evaluate_predictions(b_ls.y_test, pred_l_dnn, p_l_dnn, lang_names)
pf1 = f1_score(b_ls.y_test, pred_l_dnn, labels=list(range(len(lang_names))), average=None, zero_division=0)
lang_test_rows.append({
    "model": "NumPy DNN (hybrid_svd 128d)",
    "test_accuracy": round(ev_l_dnn["accuracy"], 4),
    "test_macro_f1": round(ev_l_dnn["macro_f1"], 4),
    "test_weighted_f1": round(ev_l_dnn["weighted_f1"], 4),
    "test_english_f1": round(float(pf1[eng_idx]), 4),
    "test_punjabi_3way_f1": round(float(np.mean(pf1[pa_indices])), 4),
    "test_roc_auc_ovr": round(float(ev_l_dnn["roc_auc_ovr_macro"]), 4),
    "ece_10bin": round(compute_calibration_ece(b_ls.y_test, p_l_dnn)["ece"], 4),
    "train_sec": None,
    "inf_sec": round(inf_t, 5),
})
lang_reports["NumPy DNN (hybrid_svd)"] = ev_l_dnn["classification_report"]

save_evidence(TABLES, "language", "final", lang_test_rows,
              [ev_l_svc, ev_l_lr, ev_l_ssvc, ev_l_dnn], b_lh.y_test, lang_names)
df_lt = pd.DataFrame(lang_test_rows)
df_lt.to_csv(TABLES / "language_test_final.csv", index=False)
(TABLES / "language_test_per_class.json").write_text(json.dumps(lang_reports, indent=2), encoding="utf-8")
print(df_lt.to_string(index=False))

# Punjabi 3-form breakdown on language test
pa_lang_rows = []
for mname, rep in lang_reports.items():
    for cname in ("Punjabi", "Romanized Punjabi", "Punjabi-English", "English", "Romanized Hindi"):
        pa_lang_rows.append({
            "model": mname,
            "class": cname,
            "precision": round(rep[cname]["precision"], 4),
            "recall": round(rep[cname]["recall"], 4),
            "f1": round(rep[cname]["f1-score"], 4),
            "support": int(rep[cname]["support"]),
        })
pd.DataFrame(pa_lang_rows).to_csv(TABLES / "language_test_punjabi_breakdown.csv", index=False)

plot_confusion_matrix(
    ev_l_svc["confusion_matrix"], lang_names,
    title="Language ID Frozen Test: LinearSVC (hybrid 40k)",
    save_path=FIGS / "language_test_best_cm.png",
)
plot_confusion_matrix(
    ev_l_dnn["confusion_matrix"], lang_names,
    title="Language ID Frozen Test: Pure-NumPy DNN (hybrid_svd 128d)",
    save_path=FIGS / "language_test_dnn_cm.png",
)

# ==============================================================================
# PART 2: GRIEVANCE DEPARTMENT FROZEN TEST (n=555) + ALL INTEGRATION VARIANTS
# ==============================================================================
print("\n--- PART 2: Grievance Frozen Test (n=555) & Integration Variants ---")
b_gc = load_handover_bundle(HANDOVER, task="grievance", representation="char_tfidf", reduction=None)
b_gs = load_handover_bundle(HANDOVER, task="grievance", representation="hybrid", reduction="svd")

rows_tr = pd.read_csv(PROC / "features" / "grievance" / "rows_train.csv")
rows_te = pd.read_csv(PROC / "features" / "grievance" / "rows_test.csv")
g_all = pd.read_csv(PROC / "grievance_dataset.csv")[["sample_id", "raw_text", "scenario_topic"]]
sid_to_raw = dict(zip(g_all["sample_id"], g_all["raw_text"]))
sid_to_topic = dict(zip(g_all["sample_id"], g_all["scenario_topic"]))

raw_tr = [sid_to_raw[s] for s in rows_tr["sample_id"]]
raw_te = [sid_to_raw[s] for s in rows_te["sample_id"]]
y_lang_tr = rows_tr["language_id"].to_numpy(dtype=np.int64)
y_lang_te = rows_te["language_id"].to_numpy(dtype=np.int64)
y_dept_tr = b_gc.y_train
y_dept_te = b_gc.y_test

# Cross-task Stage-1 probabilities on grievance train & test
g_tr_lang_feat = transform_features(tf_lang, [universal_text(t) for t in raw_tr])["hybrid"]
g_te_lang_feat = transform_features(tf_lang, [universal_text(t) for t in raw_te])["hybrid"]
P_lang_tr_xtask = stage1_svc.predict_proba(g_tr_lang_feat)
P_lang_te_xtask = stage1_svc.predict_proba(g_te_lang_feat)
pred_lang_te_xtask = np.argmax(P_lang_te_xtask, axis=1)
ev_s1_shift = evaluate_predictions(y_lang_te, pred_lang_te_xtask, P_lang_te_xtask, lang_names)
print(f"  Stage-1 cross-task on grievance test: acc={ev_s1_shift['accuracy']:.4f} macro_f1={ev_s1_shift['macro_f1']:.4f} auc={ev_s1_shift['roc_auc_ovr_macro']:.4f}")

# Routed clean test normalization check
routed_te_pred, edits_pred_te = [], 0
for txt, rid in zip(raw_te, pred_lang_te_xtask):
    rt, ed = normalize_route(txt, int(rid), return_edits=True)
    routed_te_pred.append(rt)
    edits_pred_te += len(ed)
routed_te_oracle, edits_oracle_te = [], 0
for txt, rid in zip(raw_te, y_lang_te):
    rt, ed = normalize_route(txt, int(rid), return_edits=True)
    routed_te_oracle.append(rt)
    edits_oracle_te += len(ed)
X_te_routed_pred = transform_features(tf_griev, routed_te_pred)["char_tfidf"]
X_te_routed_oracle = transform_features(tf_griev, routed_te_oracle)["char_tfidf"]

y_grp_tr = map_labels_to_groups([lang_names[i] for i in y_lang_tr])
y_grp_te_oracle = map_labels_to_groups([lang_names[i] for i in y_lang_te])
P_grp_te_xtask, grp_names = group_language_probabilities(P_lang_te_xtask, lang_names)
pred_grp_te_xtask = np.array([grp_names[i] for i in np.argmax(P_grp_te_xtask, axis=1)])
P_lang_tr_oh = one_hot_encode(y_lang_tr, len(lang_names), dtype=np.float64).T
P_lang_te_oh = one_hot_encode(y_lang_te, len(lang_names), dtype=np.float64).T

check_order(b_gc, b_gs)
griev_test_rows = []
griev_evaluations = []


def log_gt(name, preds, probs, notes=""):
    ev = evaluate_predictions(y_dept_te, preds, probs, dept_names)
    ece = compute_calibration_ece(y_dept_te, probs, n_bins=10)["ece"]
    row = {
        "model": name,
        "test_accuracy": round(ev["accuracy"], 4),
        "test_macro_f1": round(ev["macro_f1"], 4),
        "test_weighted_f1": round(ev["weighted_f1"], 4),
        "test_roc_auc_ovr": round(float(ev["roc_auc_ovr_macro"]), 4),
        "ece_10bin": round(float(ece), 4),
        "notes": notes,
    }
    griev_test_rows.append(row)
    griev_evaluations.append(ev)
    print(f"  {name:34s} | acc={row['test_accuracy']:.4f} f1={row['test_macro_f1']:.4f} auc={row['test_roc_auc_ovr']:.4f} ece={row['ece_10bin']:.4f} {notes}")
    return ev, preds, probs


# V1 Direct: LinearSVC_C5 (char_tfidf)
stage2_svc = CalibratedClassifierCV(LinearSVC(C=5.0, max_iter=3000, random_state=SEED), cv=3)
stage2_svc.fit(b_gc.X_train, y_dept_tr)
p_g_svc = stage2_svc.predict_proba(b_gc.X_test)
pred_g_svc = np.argmax(p_g_svc, axis=1)
ev_g_svc, _, _ = log_gt("V1 Direct LinearSVC_C5 (char)", pred_g_svc, p_g_svc)
if EVIDENCE is None:
    joblib.dump(stage2_svc, MODELS / "stage2_griev_linearsvc.joblib")

# V1 Direct: LogReg_C5 (char_tfidf)
stage2_lr = LogisticRegression(C=5.0, max_iter=1000, random_state=SEED)
stage2_lr.fit(b_gc.X_train, y_dept_tr)
p_g_lr = stage2_lr.predict_proba(b_gc.X_test)
log_gt("V1 Direct LogReg_C5 (char)", np.argmax(p_g_lr, axis=1), p_g_lr)

# V1 Direct: Pure-NumPy DNN (char_tfidf)
griev_dnn_char = NeuralNetwork.load(MODELS / "grievance_dnn_char_best")
p_g_dnn = griev_dnn_char.predict_proba(b_gc.X_test)
pred_g_dnn = np.argmax(p_g_dnn, axis=1)
ev_g_dnn, _, _ = log_gt("V1 Direct NumPy DNN (char)", pred_g_dnn, p_g_dnn)

# V1 Direct: Pure-NumPy DNN (hybrid_svd 128d)
griev_dnn_svd = NeuralNetwork.load(MODELS / "grievance_dnn_svd_best")
p_g_svd = griev_dnn_svd.predict_proba(b_gs.X_test)
log_gt("V1 Direct NumPy DNN (svd 128d)", np.argmax(p_g_svd, axis=1), p_g_svd)

# V2 Hard Routing Norm (cross-task)
p_v2 = stage2_svc.predict_proba(X_te_routed_pred)
log_gt("V2 Hard Route LinearSVC (x-task)", np.argmax(p_v2, axis=1), p_v2, f"edits={edits_pred_te}")

# V3 Prob Fusion (cross-task) - val winner!
stage2_fusion = CalibratedClassifierCV(LinearSVC(C=5.0, max_iter=3000, random_state=SEED), cv=3)
stage2_fusion.fit(fuse_text_and_lang_probs(b_gc.X_train, P_lang_tr_xtask), y_dept_tr)
p_v3 = stage2_fusion.predict_proba(fuse_text_and_lang_probs(b_gc.X_test, P_lang_te_xtask))
pred_v3 = np.argmax(p_v3, axis=1)
ev_v3, _, _ = log_gt("V3 Prob Fusion LinearSVC (x-task)", pred_v3, p_v3)
if EVIDENCE is None:
    joblib.dump(stage2_fusion, MODELS / "stage2_griev_fusion_linearsvc.joblib")

# V4 Hard Experts & V5 Soft MoE (cross-task)
router = GroupedExpertRouter(
    CalibratedClassifierCV(LinearSVC(C=5.0, max_iter=3000, random_state=SEED), cv=3),
    n_dept=len(dept_names), lang_names=lang_names,
)
router.fit(b_gc.X_train, y_dept_tr, y_grp_tr)
p_v4 = router.predict_proba_hard(b_gc.X_test, pred_grp_te_xtask)
log_gt("V4 Hard Experts 3grp (x-task)", np.argmax(p_v4, axis=1), p_v4)
p_v5 = router.predict_proba_soft(b_gc.X_test, P_grp_te_xtask)
log_gt("V5 Soft MoE 3grp (x-task)", np.argmax(p_v5, axis=1), p_v5)

# V6 Pure-NumPy MultiTaskDNN
mt_dnn = MultiTaskDNN.load(MODELS / "grievance_multitask_dnn_best")
p_mt_l, p_mt_d = mt_dnn.predict_proba(b_gc.X_test)
log_gt(f"V6 MultiTask NumPy DNN (lam={mt_dnn.task_lambda:.1f})", np.argmax(p_mt_d, axis=1), p_mt_d)

# V7 Oracle (diagnostic)
p_v7n = stage2_svc.predict_proba(X_te_routed_oracle)
log_gt("V7 Oracle Route LinearSVC", np.argmax(p_v7n, axis=1), p_v7n, f"edits={edits_oracle_te}")
stage2_of = CalibratedClassifierCV(LinearSVC(C=5.0, max_iter=3000, random_state=SEED), cv=3)
stage2_of.fit(fuse_text_and_lang_probs(b_gc.X_train, P_lang_tr_oh), y_dept_tr)
p_v7f = stage2_of.predict_proba(fuse_text_and_lang_probs(b_gc.X_test, P_lang_te_oh))
log_gt("V7 Oracle Fusion LinearSVC", np.argmax(p_v7f, axis=1), p_v7f)
p_v7e = router.predict_proba_hard(b_gc.X_test, y_grp_te_oracle)
log_gt("V7 Oracle Experts 3grp", np.argmax(p_v7e, axis=1), p_v7e)

save_evidence(TABLES, "grievance", "final", griev_test_rows, griev_evaluations, y_dept_te, dept_names)
if EVIDENCE is not None:
    print("Saved both final comparisons. Skipping example exports, policy, robustness and model writes.")
    sys.exit(0)

df_gt = pd.DataFrame(griev_test_rows)
df_gt.to_csv(TABLES / "grievance_test_final.csv", index=False)

# Paired ML-vs-DNN error traces (saved to CSV)
pair_sum = paired_error_summary(y_dept_te, pred_g_svc, pred_g_dnn)
print(f"  Paired LinearSVC vs NumPy DNN (char, test): {pair_sum}")
err_rows = []
for i in range(len(y_dept_te)):
    if pred_g_svc[i] != pred_g_dnn[i] or (pred_g_svc[i] != y_dept_te[i] and pred_g_dnn[i] != y_dept_te[i]):
        err_rows.append({
            "sample_id": rows_te["sample_id"].iloc[i],
            "language": lang_names[int(y_lang_te[i])],
            "scenario_topic": sid_to_topic[rows_te["sample_id"].iloc[i]],
            "true_dept": dept_names[int(y_dept_te[i])],
            "svc_pred": dept_names[int(pred_g_svc[i])],
            "dnn_pred": dept_names[int(pred_g_dnn[i])],
            "svc_ok": int(pred_g_svc[i] == y_dept_te[i]),
            "dnn_ok": int(pred_g_dnn[i] == y_dept_te[i]),
            "dnn_max_prob": round(float(np.max(p_g_dnn[i])), 4),
            "raw_text": raw_te[i],
        })
pd.DataFrame(err_rows).to_csv(TABLES / "grievance_test_error_traces.csv", index=False)

# Per-language grievance test accuracy (incl. Punjabi 3 forms!)
glang_rows = []
for lid, lname in enumerate(lang_names):
    mask = y_lang_te == lid
    glang_rows.append({
        "language": lname,
        "n_test": int(np.sum(mask)),
        "svc_v1_acc": round(float(np.mean(pred_g_svc[mask] == y_dept_te[mask])), 4),
        "fusion_v3_acc": round(float(np.mean(pred_v3[mask] == y_dept_te[mask])), 4),
        "dnn_char_acc": round(float(np.mean(pred_g_dnn[mask] == y_dept_te[mask])), 4),
        "stage1_xtask_acc": round(float(np.mean(pred_lang_te_xtask[mask] == y_lang_te[mask])), 4),
    })
df_glang = pd.DataFrame(glang_rows)
df_glang.to_csv(TABLES / "grievance_test_by_language.csv", index=False)
print("\nPer-language breakdown (grievance test):")
print(df_glang.to_string(index=False))

plot_confusion_matrix(
    ev_g_dnn["confusion_matrix"], dept_names,
    title="Grievance Frozen Test: Pure-NumPy DNN (char_tfidf)",
    save_path=FIGS / "grievance_test_dnn_cm.png",
)
plot_confusion_matrix(
    ev_v3["confusion_matrix"], dept_names,
    title="Grievance Frozen Test: V3 Prob Fusion LinearSVC (x-task)",
    save_path=FIGS / "grievance_test_fusion_cm.png",
)
plot_model_comparison(
    {r["model"]: r["test_macro_f1"] for r in reversed(griev_test_rows)},
    metric_name="Test Macro F1",
    title="Grievance Frozen Test: All Variants (Macro F1)",
    save_path=FIGS / "grievance_test_comparison.png",
)

# ==============================================================================
# PART 3: STAGE-3 CONFIDENCE POLICY ON FROZEN TEST (USING VAL THRESHOLDS ONLY!)
# ==============================================================================
print("\n--- PART 3: Stage-3 Selective Routing on Frozen Test (val-frozen thresholds) ---")
s3_val = json.loads((TABLES / "stage3_thresholds_val.json").read_text(encoding="utf-8"))
s3_rows = []
for tgt_key in ("selected_target_0.65", "selected_target_0.75"):
    thr = s3_val[tgt_key]
    for mode, alt in (("signals_only", None), ("with_ml_dnn_disagreement", pred_g_svc)):
        decs = apply_confidence_policy(
            p_g_dnn, dept_names,
            min_prob=thr["min_prob"], min_margin=thr["min_margin"], max_entropy=thr["max_entropy"],
            alt_preds=alt,
        )
        am = np.array([d["action"] == "auto_route" for d in decs])
        cov = float(np.mean(am))
        acc_acc = float(np.mean(pred_g_dnn[am] == y_dept_te[am])) if np.any(am) else 0.0
        s3_rows.append({
            "val_target": tgt_key,
            "mode": mode,
            "min_prob": thr["min_prob"],
            "min_margin": thr["min_margin"],
            "max_entropy": thr["max_entropy"],
            "test_coverage": round(cov, 4),
            "n_auto": int(np.sum(am)),
            "n_total": len(decs),
            "test_accepted_acc": round(acc_acc, 4),
        })
df_s3t = pd.DataFrame(s3_rows)
df_s3t.to_csv(TABLES / "stage3_test_final.csv", index=False)
print(df_s3t.to_string(index=False))

# ==============================================================================
# PART 4: CORPUS C ROBUSTNESS TEST (1,197 held-out variants)
# ==============================================================================
print("\n--- PART 4: Corpus C Robustness Test (n=1,197, family-separated) ---")
rob_all = pd.read_csv(PROC / "robustness" / "robustness_dataset.csv")
rob_te = rob_all[
    (rob_all["partition"] == "test") & (rob_all["evaluation_role"] == "held_out_robustness_test")
].copy().reset_index(drop=True)
assert len(rob_te) == 1197, f"Expected 1197 Corpus C test rows, got {len(rob_te)}"

# Stage-1 cross-task predictions on Corpus C raw_text
rob_lang_X = transform_features(tf_lang, [universal_text(t) for t in rob_te["raw_text"]])["hybrid"]
rob_pred_lang = np.argmax(stage1_svc.predict_proba(rob_lang_X), axis=1)
rob_true_lang = rob_te["language_id"].to_numpy(dtype=np.int64)
rob_true_dept = rob_te["department_id"].to_numpy(dtype=np.int64)

# Build 4 text views: clean parent, direct universal, hard-routed predicted, oracle-routed
rob_parent_txt = rob_te["parent_text_universal"].tolist()
rob_univ_txt = rob_te["text_universal"].tolist()
rob_pred_txt = [normalize_route(t, int(rid)) for t, rid in zip(rob_te["raw_text"], rob_pred_lang)]
rob_oracle_txt = [normalize_route(t, int(rid)) for t, rid in zip(rob_te["raw_text"], rob_true_lang)]

X_rob_parent = transform_features(tf_griev, rob_parent_txt)["char_tfidf"]
X_rob_univ = transform_features(tf_griev, rob_univ_txt)["char_tfidf"]
X_rob_pred = transform_features(tf_griev, rob_pred_txt)["char_tfidf"]
X_rob_oracle = transform_features(tf_griev, rob_oracle_txt)["char_tfidf"]

# Evaluate both LinearSVC_C5 and Pure-NumPy DNN across all 4 families + overall
rob_rows = []
for mname, pred_fn in (
    ("LinearSVC_C5", lambda X: stage2_svc.predict(X)),
    ("NumPy_DNN_char", lambda X: griev_dnn_char.predict(X)),
):
    pp_par = pred_fn(X_rob_parent)
    pp_uni = pred_fn(X_rob_univ)
    pp_pre = pred_fn(X_rob_pred)
    pp_ora = pred_fn(X_rob_oracle)

    for fam in ("formatting", "general_typo", "general_abbreviation", "rule_covered"):
        mask = (rob_te["challenge_family"] == fam).to_numpy()
        s1_acc = float(np.mean(rob_pred_lang[mask] == rob_true_lang[mask]))
        rob_rows.append({
            "model": mname,
            "challenge_family": fam,
            "n": int(np.sum(mask)),
            "stage1_lang_acc": round(s1_acc, 4),
            "parent_clean_acc": round(float(np.mean(pp_par[mask] == rob_true_dept[mask])), 4),
            "direct_univ_acc": round(float(np.mean(pp_uni[mask] == rob_true_dept[mask])), 4),
            "hard_route_pred_acc": round(float(np.mean(pp_pre[mask] == rob_true_dept[mask])), 4),
            "oracle_route_acc": round(float(np.mean(pp_ora[mask] == rob_true_dept[mask])), 4),
            "text_recovered_pred": round(float(np.mean([a == b for a, b in zip(np.array(rob_pred_txt)[mask], np.array(rob_parent_txt)[mask])])), 4),
            "text_recovered_oracle": round(float(np.mean([a == b for a, b in zip(np.array(rob_oracle_txt)[mask], np.array(rob_parent_txt)[mask])])), 4),
            "pred_match_parent_direct": round(float(np.mean(pp_uni[mask] == pp_par[mask])), 4),
            "pred_match_parent_hard": round(float(np.mean(pp_pre[mask] == pp_par[mask])), 4),
            "pred_match_parent_oracle": round(float(np.mean(pp_ora[mask] == pp_par[mask])), 4),
        })

df_rob = pd.DataFrame(rob_rows)
df_rob.to_csv(TABLES / "corpus_c_robustness_test.csv", index=False)
print(df_rob.to_string(index=False))

# Plot Corpus C accuracy by family for Pure-NumPy DNN (Direct vs Hard Route vs Oracle)
sub_dnn = df_rob[df_rob["model"] == "NumPy_DNN_char"]
x = np.arange(len(sub_dnn))
w = 0.25
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(x - w, sub_dnn["direct_univ_acc"], width=w, label="Direct (universal)", color="#7a8fa6")
ax.bar(x, sub_dnn["hard_route_pred_acc"], width=w, label="Hard Route (pred Stage-1)", color="#3b6ea5")
ax.bar(x + w, sub_dnn["oracle_route_acc"], width=w, label="Oracle Route (true lang)", color="#4a8f6f")
ax.set_xticks(x)
ax.set_xticklabels([f"{r.challenge_family}\n(n={r.n})" for r in sub_dnn.itertuples()])
ax.set_ylabel("Department Accuracy")
ax.set_title("Corpus C Robustness Test (NumPy DNN): Direct vs Hard Route vs Oracle")
ax.set_ylim(0, 0.75)
ax.grid(axis="y", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(FIGS / "corpus_c_robustness_test.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# Save summary JSON for app/demo.py Research View
summary = {
    "status": "frozen_test_complete",
    "language_test_n": int(len(b_lh.y_test)),
    "grievance_test_n": int(len(y_dept_te)),
    "corpus_c_test_n": int(len(rob_te)),
    "language_best_ml": df_lt.iloc[0].to_dict(),
    # The checkpoint was loaded. Its fit time is unavailable in this run.
    "language_numpy_dnn": next(row for row in lang_test_rows if "NumPy DNN" in row["model"]),
    "grievance_best_v3_fusion": df_gt[df_gt["model"].str.contains("V3 Prob Fusion")].iloc[0].to_dict(),
    "grievance_numpy_dnn_char": df_gt[df_gt["model"].str.contains("NumPy DNN \\(char\\)")].iloc[0].to_dict(),
    "stage1_cross_task_grievance_test_macro_f1": round(ev_s1_shift["macro_f1"], 4),
    "stage3_val_frozen_target_0.65": s3_val["selected_target_0.65"],
    "paired_svc_vs_dnn_test": pair_sum,
}
(MODELS / "run_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")

print("\n=== ALL FROZEN TEST ARTIFACTS SAVED CLEANLY ===")
