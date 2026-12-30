"""Real Experiment Run 3 (VAL ONLY): Integration Variants, MultiTaskDNN, Oracle & Stage-3 Confidence.

Does NOT touch test split.
Uses:
  - Stage-1 cross-task language ID trained on language train (41,079 rows, 0 overlap with grievance)
  - Stage-1 in-domain 5-fold group-disjoint OOF language ID on grievance train (1,800 rows)
  - All Blueprint integration variants + Diagnostic Oracle on grievance val (415 rows)
  - Pure-NumPy dual-head MultiTaskDNN sweeping task_lambda in [0.0, 0.1, 0.3, 0.5, 0.7]
  - Stage-3 ECE calibration, coverage-vs-accuracy curve, ML-vs-DNN disagreement, sample clarification prompts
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
from sklearn.svm import LinearSVC

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data_loader import load_handover_bundle
from src.eval import evaluate_predictions, paired_error_summary, plot_model_comparison
from src.ml.confidence import (
    apply_confidence_policy,
    compute_calibration_ece,
    select_review_thresholds,
    uncertainty_signals,
)
from src.ml.routing import (
    GroupedExpertRouter,
    compute_oof_language_probs,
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

print("=== RUN 3: INTEGRATION VARIANTS, MULTITASK DNN, ORACLE & STAGE-3 (VAL ONLY) ===")

# 1. Load metadata & grievance char_tfidf bundle
label_map = json.loads((PROC / "label_map.json").read_text(encoding="utf-8"))
lang_names = [str(c) for c in label_map["language_order"]]
dept_names = [str(c) for c in label_map["department_order"]]

b_g = load_handover_bundle(HANDOVER, task="grievance", representation="char_tfidf", reduction=None)
rows_tr = pd.read_csv(PROC / "features" / "grievance" / "rows_train.csv")
rows_va = pd.read_csv(PROC / "features" / "grievance" / "rows_val.csv")
g_all = pd.read_csv(PROC / "grievance_dataset.csv")[["sample_id", "raw_text", "normalized_text", "language_id", "department_id"]]
sid_to_raw = dict(zip(g_all["sample_id"], g_all["raw_text"]))

raw_tr = [sid_to_raw[s] for s in rows_tr["sample_id"]]
raw_va = [sid_to_raw[s] for s in rows_va["sample_id"]]
y_lang_tr = rows_tr["language_id"].to_numpy(dtype=np.int64)
y_lang_va = rows_va["language_id"].to_numpy(dtype=np.int64)
y_dept_tr = b_g.y_train
y_dept_va = b_g.y_val
groups_tr = rows_tr["paraphrase_group"].to_numpy()

# Confirm alignment
assert np.array_equal(y_dept_tr, rows_tr["department_id"].to_numpy(dtype=np.int64))
assert np.array_equal(y_dept_va, rows_va["department_id"].to_numpy(dtype=np.int64))

X_tr = b_g.X_train
X_va = b_g.X_val

# 2. Load frozen transformers
tf_lang = joblib.load(PROC / "features" / "language" / "full_transformers.joblib")
tf_griev = joblib.load(PROC / "features" / "grievance" / "full_transformers.joblib")

# 3. Stage-1 cross-task language ID (trained on language train=41,079, zero overlap with grievance)
print("\n--- Step 1: Stage-1 Language Probabilities (Cross-Task vs In-Domain OOF) ---")
b_l = load_handover_bundle(HANDOVER, task="language", representation="hybrid", reduction=None)
t0 = time.perf_counter()
stage1_xtask = CalibratedClassifierCV(LinearSVC(C=1.0, max_iter=3000, random_state=SEED), cv=3)
stage1_xtask.fit(b_l.X_train, b_l.y_train)
print(f"  Trained Stage-1 cross-task LinearSVC(hybrid) in {time.perf_counter() - t0:.2f}s")

g_tr_lang_feat = transform_features(tf_lang, [universal_text(t) for t in raw_tr])["hybrid"]
g_va_lang_feat = transform_features(tf_lang, [universal_text(t) for t in raw_va])["hybrid"]
P_lang_tr_xtask = stage1_xtask.predict_proba(g_tr_lang_feat)
P_lang_va_xtask = stage1_xtask.predict_proba(g_va_lang_feat)
pred_lang_tr_xtask = np.argmax(P_lang_tr_xtask, axis=1)
pred_lang_va_xtask = np.argmax(P_lang_va_xtask, axis=1)

ev_l_xtask = evaluate_predictions(y_lang_va, pred_lang_va_xtask, P_lang_va_xtask, lang_names)
print(f"  Cross-task Stage-1 on grievance val: acc={ev_l_xtask['accuracy']:.4f} macro_f1={ev_l_xtask['macro_f1']:.4f} auc={ev_l_xtask['roc_auc_ovr_macro']:.4f}")

# Stage-1 in-domain 5-fold group-disjoint OOF (grievance char_tfidf)
s1_base = LogisticRegression(C=5.0, max_iter=1000, random_state=SEED)
P_lang_tr_oof = compute_oof_language_probs(
    s1_base, X_tr, y_lang_tr, groups_train=groups_tr, n_classes=len(lang_names), cv_splits=5, seed=SEED
)
s1_indom = LogisticRegression(C=5.0, max_iter=1000, random_state=SEED)
s1_indom.fit(X_tr, y_lang_tr)
P_lang_va_indom = s1_indom.predict_proba(X_va)
pred_lang_tr_oof = np.argmax(P_lang_tr_oof, axis=1)
pred_lang_va_indom = np.argmax(P_lang_va_indom, axis=1)
ev_l_indom = evaluate_predictions(y_lang_va, pred_lang_va_indom, P_lang_va_indom, lang_names)
print(f"  In-domain  Stage-1 on grievance val: acc={ev_l_indom['accuracy']:.4f} macro_f1={ev_l_indom['macro_f1']:.4f} auc={ev_l_indom['roc_auc_ovr_macro']:.4f}")

# Count actual normalization edits under cross-task routing vs oracle routing on clean val
n_edits_pred = 0
routed_va_pred = []
for txt, rid in zip(raw_va, pred_lang_va_xtask):
    r_txt, eds = normalize_route(txt, int(rid), return_edits=True)
    n_edits_pred += len(eds)
    routed_va_pred.append(r_txt)
n_edits_oracle = 0
routed_va_oracle = []
for txt, rid in zip(raw_va, y_lang_va):
    r_txt, eds = normalize_route(txt, int(rid), return_edits=True)
    n_edits_oracle += len(eds)
    routed_va_oracle.append(r_txt)
print(f"  Clean val rule edits: cross-task predicted={n_edits_pred}, oracle={n_edits_oracle}")

# Save Stage-1 domain-shift summary
pd.DataFrame([
    {"stage1_source": "cross_task_wikipedia_comilingua", "val_acc": round(ev_l_xtask["accuracy"], 4), "val_macro_f1": round(ev_l_xtask["macro_f1"], 4), "val_roc_auc_ovr": round(ev_l_xtask["roc_auc_ovr_macro"], 4), "clean_val_route_edits": n_edits_pred},
    {"stage1_source": "in_domain_grievance_oof", "val_acc": round(ev_l_indom["accuracy"], 4), "val_macro_f1": round(ev_l_indom["macro_f1"], 4), "val_roc_auc_ovr": round(ev_l_indom["roc_auc_ovr_macro"], 4), "clean_val_route_edits": n_edits_oracle},
]).to_csv(TABLES / "stage1_domain_shift_val.csv", index=False)

# 4. Compare all Blueprint integration variants on grievance val
print("\n--- Step 2: Blueprint Integration Variants (Stage-2 = LogReg C=5 & LinearSVC C=5) ---")
variant_rows = []


def log_variant(variant_name, backbone, p_source, preds, probs, notes=""):
    ev = evaluate_predictions(y_dept_va, preds, probs, dept_names)
    row = {
        "variant": variant_name,
        "backbone": backbone,
        "lang_source": p_source,
        "val_accuracy": round(ev["accuracy"], 4),
        "val_macro_f1": round(ev["macro_f1"], 4),
        "val_weighted_f1": round(ev["weighted_f1"], 4),
        "val_roc_auc_ovr": round(float(ev["roc_auc_ovr_macro"]), 4) if ev["roc_auc_ovr_macro"] is not None else None,
        "notes": notes,
    }
    variant_rows.append(row)
    print(f"  {variant_name:26s} | {backbone:12s} | {p_source:11s} | acc={row['val_accuracy']:.4f} f1={row['val_macro_f1']:.4f} auc={row['val_roc_auc_ovr']:.4f} {notes}")
    return ev, preds, probs


# Oracle one-hot
P_lang_tr_oh = one_hot_encode(y_lang_tr, len(lang_names), dtype=np.float64).T
P_lang_va_oh = one_hot_encode(y_lang_va, len(lang_names), dtype=np.float64).T

# Group labels and grouped probabilities (3 experts: english, indic, mixed)
y_grp_tr = map_labels_to_groups([lang_names[i] for i in y_lang_tr])
y_grp_va_oracle = map_labels_to_groups([lang_names[i] for i in y_lang_va])
P_grp_va_xtask, grp_names = group_language_probabilities(P_lang_va_xtask, lang_names)
P_grp_va_indom, _ = group_language_probabilities(P_lang_va_indom, lang_names)
P_grp_va_oracle, _ = group_language_probabilities(P_lang_va_oh, lang_names)
pred_grp_va_xtask = np.array([grp_names[i] for i in np.argmax(P_grp_va_xtask, axis=1)])
pred_grp_va_indom = np.array([grp_names[i] for i in np.argmax(P_grp_va_indom, axis=1)])

# Routed char_tfidf matrices
X_va_routed_pred = transform_features(tf_griev, routed_va_pred)["char_tfidf"]
X_va_routed_oracle = transform_features(tf_griev, routed_va_oracle)["char_tfidf"]

saved_svc_direct_preds = None
saved_svc_direct_probs = None

for bb_name, est_factory in (
    ("LinearSVC_C5", lambda: CalibratedClassifierCV(LinearSVC(C=5.0, max_iter=3000, random_state=SEED), cv=3)),
    ("LogReg_C5", lambda: LogisticRegression(C=5.0, max_iter=1000, random_state=SEED)),
):
    # V1: Direct (language-agnostic)
    clf_dir = est_factory()
    clf_dir.fit(X_tr, y_dept_tr)
    p_dir = clf_dir.predict_proba(X_va)
    pred_dir = np.argmax(p_dir, axis=1)
    log_variant("V1_Direct_Agnostic", bb_name, "none", pred_dir, p_dir)
    if bb_name == "LinearSVC_C5":
        saved_svc_direct_preds = pred_dir
        saved_svc_direct_probs = p_dir

    # V2: Hard routing normalization (cross-task predicted)
    p_hr = clf_dir.predict_proba(X_va_routed_pred)
    log_variant("V2_Hard_Route_Norm", bb_name, "cross_task", np.argmax(p_hr, axis=1), p_hr, f"edits={n_edits_pred}")

    # V3: OOF probability fusion [X_text || P_lang] (cross-task & in-domain)
    for src_name, P_tr_s, P_va_s in (
        ("cross_task", P_lang_tr_xtask, P_lang_va_xtask),
        ("in_dom_oof", P_lang_tr_oof, P_lang_va_indom),
    ):
        X_tr_f = fuse_text_and_lang_probs(X_tr, P_tr_s)
        X_va_f = fuse_text_and_lang_probs(X_va, P_va_s)
        clf_f = est_factory()
        clf_f.fit(X_tr_f, y_dept_tr)
        p_f = clf_f.predict_proba(X_va_f)
        log_variant("V3_Prob_Fusion", bb_name, src_name, np.argmax(p_f, axis=1), p_f)

    # V4: 3-Group Specialist Experts (Hard) & V5: Soft MoE
    router = GroupedExpertRouter(est_factory(), n_dept=len(dept_names), lang_names=lang_names)
    router.fit(X_tr, y_dept_tr, y_grp_tr)
    p_exp_hx = router.predict_proba_hard(X_va, pred_grp_va_xtask)
    log_variant("V4_Hard_Experts_3grp", bb_name, "cross_task", np.argmax(p_exp_hx, axis=1), p_exp_hx)
    p_exp_hi = router.predict_proba_hard(X_va, pred_grp_va_indom)
    log_variant("V4_Hard_Experts_3grp", bb_name, "in_dom_oof", np.argmax(p_exp_hi, axis=1), p_exp_hi)

    p_moe_x = router.predict_proba_soft(X_va, P_grp_va_xtask)
    log_variant("V5_Soft_MoE_3grp", bb_name, "cross_task", np.argmax(p_moe_x, axis=1), p_moe_x)
    p_moe_i = router.predict_proba_soft(X_va, P_grp_va_indom)
    log_variant("V5_Soft_MoE_3grp", bb_name, "in_dom_oof", np.argmax(p_moe_i, axis=1), p_moe_i)

    # V7 (Diagnostic): Oracle routing (norm, fusion, hard experts)
    p_on = clf_dir.predict_proba(X_va_routed_oracle)
    log_variant("V7_Oracle_Route_Norm", bb_name, "oracle", np.argmax(p_on, axis=1), p_on, f"edits={n_edits_oracle}")
    clf_of = est_factory()
    clf_of.fit(fuse_text_and_lang_probs(X_tr, P_lang_tr_oh), y_dept_tr)
    p_of = clf_of.predict_proba(fuse_text_and_lang_probs(X_va, P_lang_va_oh))
    log_variant("V7_Oracle_Prob_Fusion", bb_name, "oracle", np.argmax(p_of, axis=1), p_of)
    p_oe = router.predict_proba_hard(X_va, y_grp_va_oracle)
    log_variant("V7_Oracle_Experts_3grp", bb_name, "oracle", np.argmax(p_oe, axis=1), p_oe)

# 5. Variant 6: Pure-NumPy Dual-Head MultiTaskDNN sweeping lambda
print("\n--- Step 3: Variant 6 - Pure-NumPy MultiTaskDNN (char_tfidf, float32) ---")
mt_rows = []
best_mt_f1 = -1.0
best_mt_model = None
best_mt_lam = None
best_mt_probs_dept = None
for lam in (0.0, 0.1, 0.3, 0.5, 0.7):
    t0 = time.perf_counter()
    mt = MultiTaskDNN(
        shared_dims=[X_tr.shape[1], 64],
        n_lang=len(lang_names),
        n_dept=len(dept_names),
        hidden_activation="relu",
        initialization="he",
        optimizer="adam",
        learning_rate=0.003,
        task_lambda=lam,
        l2_lambda=0.01,
        seed=SEED,
        dtype=np.float32,
        lang_names=lang_names,
        dept_names=dept_names,
    )
    h = mt.fit(
        X_tr, y_lang_tr, y_dept_tr,
        X_val=X_va, y_lang_val=y_lang_va, y_dept_val=y_dept_va,
        epochs=40, batch_size=64, early_stopping=True, patience=8,
    )
    t_sec = time.perf_counter() - t0
    p_l, p_d = mt.predict_proba(X_va)
    ev_l = evaluate_predictions(y_lang_va, np.argmax(p_l, axis=1), p_l, lang_names)
    ev_d = evaluate_predictions(y_dept_va, np.argmax(p_d, axis=1), p_d, dept_names)
    mt_rows.append({
        "task_lambda": lam,
        "epochs_run": len(h["epoch"]),
        "best_epoch": mt.best_epoch,
        "lang_val_acc": round(ev_l["accuracy"], 4),
        "lang_val_macro_f1": round(ev_l["macro_f1"], 4),
        "dept_val_acc": round(ev_d["accuracy"], 4),
        "dept_val_macro_f1": round(ev_d["macro_f1"], 4),
        "dept_val_roc_auc_ovr": round(float(ev_d["roc_auc_ovr_macro"]), 4),
        "train_sec": round(t_sec, 3),
    })
    print(f"  MultiTaskDNN lam={lam:.1f} ep={len(h['epoch']):2d} (best={mt.best_epoch:2d}) lang_f1={ev_l['macro_f1']:.4f} dept_acc={ev_d['accuracy']:.4f} dept_f1={ev_d['macro_f1']:.4f} t={t_sec:.2f}s")
    if ev_d["macro_f1"] > best_mt_f1:
        best_mt_f1 = ev_d["macro_f1"]
        best_mt_model = mt
        best_mt_lam = lam
        best_mt_probs_dept = p_d

pd.DataFrame(mt_rows).to_csv(TABLES / "multitask_lambda_sweep_val.csv", index=False)
best_mt_model.save(MODELS / "grievance_multitask_dnn_best")
log_variant(
    "V6_MultiTask_NumPy_DNN", f"lam={best_mt_lam:.1f}", "joint_head",
    np.argmax(best_mt_probs_dept, axis=1), best_mt_probs_dept, "shared_[9685,64]"
)

df_var = pd.DataFrame(variant_rows)
df_var.to_csv(TABLES / "integration_variants_val.csv", index=False)

# Plot key LinearSVC + MultiTaskDNN + Run 1C single-task DNN summary
best_dnn = NeuralNetwork.load(MODELS / "grievance_dnn_char_best")
p_dnn_va = best_dnn.predict_proba(X_va)
pred_dnn_va = np.argmax(p_dnn_va, axis=1)
single_dnn = evaluate_predictions(y_dept_va, pred_dnn_va, p_dnn_va, dept_names)
plot_scores = {
    "V1 Direct (LinearSVC)": float(df_var[(df_var.variant == "V1_Direct_Agnostic") & (df_var.backbone == "LinearSVC_C5")].val_macro_f1.iloc[0]),
    "V2 Hard Route (LinearSVC)": float(df_var[(df_var.variant == "V2_Hard_Route_Norm") & (df_var.backbone == "LinearSVC_C5")].val_macro_f1.iloc[0]),
    "V3 Fusion x-task (LinearSVC)": float(df_var[(df_var.variant == "V3_Prob_Fusion") & (df_var.backbone == "LinearSVC_C5") & (df_var.lang_source == "cross_task")].val_macro_f1.iloc[0]),
    "V3 Fusion in-dom (LinearSVC)": float(df_var[(df_var.variant == "V3_Prob_Fusion") & (df_var.backbone == "LinearSVC_C5") & (df_var.lang_source == "in_dom_oof")].val_macro_f1.iloc[0]),
    "V4 Hard Experts (x-task)": float(df_var[(df_var.variant == "V4_Hard_Experts_3grp") & (df_var.backbone == "LinearSVC_C5") & (df_var.lang_source == "cross_task")].val_macro_f1.iloc[0]),
    "V5 Soft MoE (x-task)": float(df_var[(df_var.variant == "V5_Soft_MoE_3grp") & (df_var.backbone == "LinearSVC_C5") & (df_var.lang_source == "cross_task")].val_macro_f1.iloc[0]),
    "V5 Soft MoE (in-dom)": float(df_var[(df_var.variant == "V5_Soft_MoE_3grp") & (df_var.backbone == "LinearSVC_C5") & (df_var.lang_source == "in_dom_oof")].val_macro_f1.iloc[0]),
    f"V6 MultiTask DNN (lam={best_mt_lam:.1f})": round(best_mt_f1, 4),
    "V7 Oracle Fusion (LinearSVC)": float(df_var[(df_var.variant == "V7_Oracle_Prob_Fusion") & (df_var.backbone == "LinearSVC_C5")].val_macro_f1.iloc[0]),
    "Single-Task DNN (Run 1C)": round(single_dnn["macro_f1"], 4),
}
plot_model_comparison(
    plot_scores, metric_name="Val Macro F1",
    title="SAMVAAD Integration Variants & Oracle (Grievance val)",
    save_path=FIGS / "integration_variants_val.png",
)

# 6. Stage-3 Uncertainty, Calibration (ECE) & Clarification Policy (val only)
print("\n--- Step 4: Stage-3 Confidence, Calibration & Clarification Policy (val) ---")

# ECE for both DNN and LinearSVC
ece_dnn = compute_calibration_ece(y_dept_va, p_dnn_va, n_bins=10)
ece_svc = compute_calibration_ece(y_dept_va, saved_svc_direct_probs, n_bins=10)
disagree_summary = paired_error_summary(y_dept_va, saved_svc_direct_preds, pred_dnn_va)
print(f"  ECE (10 bins): NumPy DNN={ece_dnn['ece']:.4f} | LinearSVC={ece_svc['ece']:.4f}")
print(f"  ML-vs-DNN paired summary: {disagree_summary}")

# Reliability diagram
fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
for label, ece_obj, color in (
    (f"NumPy DNN (ECE={ece_dnn['ece']:.3f})", ece_dnn, "#3b6ea5"),
    (f"LinearSVC (ECE={ece_svc['ece']:.3f})", ece_svc, "#d9822b"),
):
    xs = [bn["avg_confidence"] for bn in ece_obj["bins"]]
    ys = [bn["avg_accuracy"] for bn in ece_obj["bins"]]
    ax.plot(xs, ys, marker="o", linewidth=2, color=color, label=label)
ax.set_xlabel("Mean Predicted Confidence")
ax.set_ylabel("Empirical Accuracy")
ax.set_title("Stage-3 Reliability Diagram (Grievance val)")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(FIGS / "stage3_calibration_ece.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# Coverage vs Accepted Accuracy curve across min_prob thresholds
sigs = uncertainty_signals(p_dnn_va, primary_preds=pred_dnn_va, alt_preds=saved_svc_direct_preds)
cov_rows = []
for mp in np.linspace(0.15, 0.85, 15):
    acc_mask = sigs["max_prob"] >= mp
    cov = float(np.mean(acc_mask))
    acc_val = float(np.mean(pred_dnn_va[acc_mask] == y_dept_va[acc_mask])) if cov > 0 else float("nan")
    cov_rows.append({"min_prob": round(float(mp), 2), "coverage": round(cov, 4), "accepted_acc": round(acc_val, 4) if cov > 0 else None, "n_accepted": int(np.sum(acc_mask))})
df_cov = pd.DataFrame(cov_rows)
df_cov.to_csv(TABLES / "stage3_coverage_accuracy_val.csv", index=False)

valid_cov = df_cov.dropna(subset=["accepted_acc"])
fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.plot(valid_cov["coverage"], valid_cov["accepted_acc"], marker="o", linewidth=2, color="#4a8f6f")
for r in valid_cov.iloc[::2].itertuples():
    ax.annotate(f"p>={r.min_prob:.2f}", (r.coverage, r.accepted_acc), textcoords="offset points", xytext=(5, 4), fontsize=8)
ax.set_xlabel("Auto-Route Coverage (fraction of val)")
ax.set_ylabel("Accepted Accuracy")
ax.set_title("Stage-3 Selective Routing: Coverage vs Accuracy (Grievance val)")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIGS / "stage3_coverage_accuracy.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# Select validation thresholds (realistic target for unseen-topic val: 0.65)
thr_65 = select_review_thresholds(y_dept_va, p_dnn_va, target_accepted_acc=0.65)
thr_75 = select_review_thresholds(y_dept_va, p_dnn_va, target_accepted_acc=0.75)
print(f"  Val thresholds (target 0.65): {thr_65}")
print(f"  Val thresholds (target 0.75): {thr_75}")

# Apply policy with & without ML-vs-DNN disagreement
dec_no_dis = apply_confidence_policy(
    p_dnn_va, dept_names,
    min_prob=thr_65["min_prob"], min_margin=thr_65["min_margin"], max_entropy=thr_65["max_entropy"],
)
dec_with_dis = apply_confidence_policy(
    p_dnn_va, dept_names,
    min_prob=thr_65["min_prob"], min_margin=thr_65["min_margin"], max_entropy=thr_65["max_entropy"],
    alt_preds=saved_svc_direct_preds,
)

for label, decs in (("signals_only", dec_no_dis), ("with_ml_dnn_disagreement", dec_with_dis)):
    auto_mask = np.array([d["action"] == "auto_route" for d in decs])
    cov = float(np.mean(auto_mask))
    auto_acc = float(np.mean(pred_dnn_va[auto_mask] == y_dept_va[auto_mask])) if np.any(auto_mask) else 0.0
    print(f"  Policy [{label:24s}]: coverage={cov:.4f} ({int(np.sum(auto_mask))}/{len(decs)}) accepted_acc={auto_acc:.4f}")

(TABLES / "stage3_thresholds_val.json").write_text(
    json.dumps({
        "ece_dnn": ece_dnn["ece"],
        "ece_linearsvc": ece_svc["ece"],
        "paired_ml_vs_dnn": disagree_summary,
        "selected_target_0.65": thr_65,
        "selected_target_0.75": thr_75,
    }, indent=2),
    encoding="utf-8",
)

# Save sample decisions (5 auto_route + 10 clarify)
sample_rows = []
for i, d in enumerate(dec_with_dis):
    sample_rows.append({
        "sample_id": rows_va["sample_id"].iloc[i],
        "true_dept": dept_names[int(y_dept_va[i])],
        "pred_dept": d["predicted_department"],
        "correct": int(pred_dnn_va[i] == y_dept_va[i]),
        "action": d["action"],
        "max_prob": round(d["max_prob"], 4),
        "margin": round(d["margin"], 4),
        "entropy": round(d["entropy"], 4),
        "disagreement": int(d["disagreement"]),
        "raw_text": raw_va[i],
        "prompt": d["prompt"] or "",
    })
df_dec = pd.DataFrame(sample_rows)
df_samples = pd.concat([
    df_dec[df_dec["action"] == "auto_route"].head(5),
    df_dec[df_dec["action"] == "clarify"].head(10),
], ignore_index=True)
df_samples.to_csv(TABLES / "stage3_sample_decisions.csv", index=False)

print("\nSaved integration_variants_val.csv, multitask_lambda_sweep_val.csv, stage1_domain_shift_val.csv, stage3_*.{csv,json}, checkpoint, and 3 plots.")
