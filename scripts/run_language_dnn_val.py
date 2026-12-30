"""Real Experiment Run 2B (VAL ONLY): Language ID Pure-NumPy DNN Suite (7 classes).

Uses hybrid/svd (128d dense, train=41,079, val=9,481). Does NOT touch test split.
Documented compute budget:
- sgd runs 1 full epoch = 41,079 updates (more updates than 20 epochs of batch_size=256!).
- Other 5 optimizers run 20 epochs (batch_size=256 for mini-batch variants).
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data_loader import load_handover_bundle
from src.eval.plots import plot_regularization
from src.eval import (
    evaluate_predictions,
    plot_confusion_matrix,
    plot_curves_comparison,
    plot_model_comparison,
    plot_overfitting_curve,
)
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

b = load_handover_bundle(HANDOVER, task="language", representation="hybrid", reduction="svd")
X_tr = np.asarray(b.X_train, dtype=np.float32)
X_va = np.asarray(b.X_val, dtype=np.float32)
y_tr = b.y_train
y_va = b.y_val
class_names = b.class_names
eng_idx = class_names.index("English")
pa_indices = [
    class_names.index("Punjabi"),
    class_names.index("Romanized Punjabi"),
    class_names.index("Punjabi-English"),
]

n_in = X_tr.shape[1]
n_out = len(class_names)
base_dims = [n_in, 128, 64, n_out]
base_params = initialize_parameters(base_dims, method="he", seed=SEED, dtype=np.float32)
EPOCHS = 20
BATCH_SIZE = 256

print(f"=== LANGUAGE ID NUMPY DNN SUITE (VAL ONLY) | train={len(y_tr)}, val={len(y_va)}, dim={n_in}, classes={n_out} ===")


def score_model(m):
    t1 = time.perf_counter()
    probs = m.predict_proba(X_va, batch_size=1024)
    inf_sec = time.perf_counter() - t1
    preds = np.argmax(probs, axis=1)
    ev = evaluate_predictions(y_va, preds, probs, class_names)
    pf1 = f1_score(y_va, preds, labels=list(range(n_out)), average=None, zero_division=0)
    return ev, float(pf1[eng_idx]), float(np.mean(pf1[pa_indices])), inf_sec


# 1. All 6 optimizers from identical deep-copied weights
lr_map = {
    "batch_gd": 0.5,
    "sgd": 0.005,
    "mini_batch_gd": 0.1,
    "momentum": 0.05,
    "rmsprop": 0.002,
    "adam": 0.003,
}
opt_histories = {}
opt_rows = []
for opt_name in SUPPORTED_OPTIMIZERS:
    ep = 1 if opt_name == "sgd" else EPOCHS
    m = NeuralNetwork(
        base_dims,
        ["relu", "relu", "softmax"],
        optimizer=opt_name,
        learning_rate=lr_map[opt_name],
        seed=SEED,
        dtype=np.float32,
        class_names=class_names,
        initial_parameters=copy_parameters(base_params),
    )
    h = m.fit(X_tr, y_tr, X_val=X_va, y_val=y_va, epochs=ep, batch_size=BATCH_SIZE, eval_batch_size=2048)
    opt_histories[opt_name] = h
    ev, eng_f1, pa3_f1, inf_sec = score_model(m)
    row = {
        "optimizer": opt_name,
        "lr": lr_map[opt_name],
        "epochs": ep,
        "updates": m.total_updates,
        "final_train_loss": round(h["train_data_loss"][-1], 4),
        "final_val_loss": round(h["val_loss"][-1], 4),
        "val_acc": round(ev["accuracy"], 4),
        "val_macro_f1": round(ev["macro_f1"], 4),
        "val_eng_f1": round(eng_f1, 4),
        "val_pa3_f1": round(pa3_f1, 4),
        "elapsed_sec": round(h["elapsed_sec"][-1], 3),
        "inf_sec": round(inf_sec, 5),
        "nonfinite_steps": int(sum(h["nonfinite_steps"])),
    }
    opt_rows.append(row)
    print(f"  opt={opt_name:14s} ep={ep:2d} upd={row['updates']:5d} acc={row['val_acc']:.4f} f1={row['val_macro_f1']:.4f} eng={row['val_eng_f1']:.4f} loss={row['final_val_loss']:.4f} t={row['elapsed_sec']:.2f}s")

pd.DataFrame(opt_rows).to_csv(TABLES / "language_dnn_optimizers.csv", index=False)
plot_curves_comparison(
    {k: opt_histories[k] for k in opt_histories if k != "sgd"},
    metric="val_loss",
    ylabel="Validation Loss",
    title="Language ID DNN: Optimizers (20 epochs, identical initial weights)",
    save_path=FIGS / "language_dnn_optimizers.png",
)
plot_curves_comparison(
    {k: opt_histories[k] for k in ("mini_batch_gd", "momentum", "adam")},
    metric="val_loss",
    ylabel="Validation Loss",
    title="Language ID DNN: Mini-Batch GD vs Momentum vs Adam (val)",
    save_path=FIGS / "language_dnn_opt_3way.png",
)

# 2. Activation functions
print("\n--- Activations ---")
act_histories = {}
act_rows = []
for act in ("sigmoid", "tanh", "relu", "leaky_relu"):
    init = "he" if "relu" in act else "xavier"
    m = NeuralNetwork(
        base_dims, [act, act, "softmax"], initialization=init, optimizer="adam",
        learning_rate=0.003, seed=SEED, dtype=np.float32, class_names=class_names,
    )
    h = m.fit(X_tr, y_tr, X_val=X_va, y_val=y_va, epochs=EPOCHS, batch_size=BATCH_SIZE, eval_batch_size=2048)
    act_histories[act] = h
    ev, eng_f1, pa3_f1, _ = score_model(m)
    row = {
        "activation": act, "init": init, "val_acc": round(ev["accuracy"], 4),
        "val_macro_f1": round(ev["macro_f1"], 4), "val_eng_f1": round(eng_f1, 4),
        "val_loss": round(h["val_loss"][-1], 4), "elapsed_sec": round(h["elapsed_sec"][-1], 3),
    }
    act_rows.append(row)
    print(f"  act={act:12s} init={init:6s} acc={row['val_acc']:.4f} f1={row['val_macro_f1']:.4f} eng={row['val_eng_f1']:.4f} loss={row['val_loss']:.4f}")
pd.DataFrame(act_rows).to_csv(TABLES / "language_dnn_activations.csv", index=False)
plot_curves_comparison(
    act_histories, metric="val_loss", ylabel="Validation Loss",
    title="Language ID DNN: Activation Function Comparison",
    save_path=FIGS / "language_dnn_activations.png",
)

# 3. Regularization ablation (30 epochs)
print("\n--- Regularization ---")
reg_specs = [
    ("none", 0.0, 0.0, 0.0, False),
    ("L1_0.0005", 0.0005, 0.0, 0.0, False),
    ("L2_0.001", 0.0, 0.001, 0.0, False),
    ("dropout_0.2", 0.0, 0.0, 0.2, False),
    ("L2_0.001_plus_early_stopping", 0.0, 0.001, 0.0, True),
]
reg_rows = []
reg_hists = {}
for name, l1, l2, drop, es in reg_specs:
    m = NeuralNetwork(
        base_dims, ["relu", "relu", "softmax"], initialization="he", optimizer="adam",
        learning_rate=0.003, l1_lambda=l1, l2_lambda=l2, dropout_rate=drop,
        seed=SEED, dtype=np.float32, class_names=class_names,
    )
    h = m.fit(
        X_tr, y_tr, X_val=X_va, y_val=y_va, epochs=30, batch_size=BATCH_SIZE,
        early_stopping=es, patience=6, eval_batch_size=2048,
    )
    reg_hists[name] = h
    idx = h["epoch"].index(m.best_epoch) if es else -1
    ev, eng_f1, pa3_f1, _ = score_model(m)
    row = {
        "setting": name, "epochs_run": len(h["epoch"]), "best_epoch": m.best_epoch,
        "evaluated_epoch": h["epoch"][idx],
        "train_acc": round(h["train_acc"][idx], 4), "val_acc": round(ev["accuracy"], 4),
        "val_macro_f1": round(ev["macro_f1"], 4), "val_eng_f1": round(eng_f1, 4),
        "val_loss": round(h["val_loss"][idx], 4),
    }
    reg_rows.append(row)
    print(f"  reg={name:15s} ep={row['epochs_run']:2d} (best={row['best_epoch']:2d}) tr_acc={row['train_acc']:.4f} val_acc={row['val_acc']:.4f} f1={row['val_macro_f1']:.4f} eng={row['val_eng_f1']:.4f} loss={row['val_loss']:.4f}")
pd.DataFrame(reg_rows).to_csv(TABLES / "language_dnn_regularization_by_epoch.csv", index=False)
plot_regularization(reg_rows, "language", FIGS / "language_dnn_regularization.png")
plot_overfitting_curve(
    reg_hists["none"],
    title="Language ID DNN (No Regularization): Train vs Val Loss",
    save_path=FIGS / "language_dnn_overfitting.png",
)

# 4. Compact architecture & optimizer tuning (val selection, float32)
print("\n--- Compact Architecture / Hyperparameter Search ---")
tune_cfgs = [
    {"name": "mlp128_relu_adam_lr3e-3", "dims": [n_in, 128, n_out], "acts": ["relu", "softmax"], "init": "he", "opt": "adam", "lr": 0.003, "l2": 0.0005, "drop": 0.0, "bs": 256},
    {"name": "mlp256_relu_adam_lr3e-3", "dims": [n_in, 256, n_out], "acts": ["relu", "softmax"], "init": "he", "opt": "adam", "lr": 0.003, "l2": 0.0005, "drop": 0.0, "bs": 256},
    {"name": "mlp256_128_relu_adam_lr2e-3_d0.2", "dims": [n_in, 256, 128, n_out], "acts": ["relu", "relu", "softmax"], "init": "he", "opt": "adam", "lr": 0.002, "l2": 0.0005, "drop": 0.2, "bs": 256},
    {"name": "mlp128_64_relu_adam_lr3e-3_l2_1e-4", "dims": [n_in, 128, 64, n_out], "acts": ["relu", "relu", "softmax"], "init": "he", "opt": "adam", "lr": 0.003, "l2": 0.0001, "drop": 0.0, "bs": 128},
    {"name": "mlp128_64_leaky_adam_lr3e-3", "dims": [n_in, 128, 64, n_out], "acts": ["leaky_relu", "leaky_relu", "softmax"], "init": "he", "opt": "adam", "lr": 0.003, "l2": 0.0005, "drop": 0.0, "bs": 256},
    {"name": "mlp128_64_relu_rmsprop_lr2e-3", "dims": [n_in, 128, 64, n_out], "acts": ["relu", "relu", "softmax"], "init": "he", "opt": "rmsprop", "lr": 0.002, "l2": 0.0005, "drop": 0.0, "bs": 256},
]
tune_rows = []
best_f1 = -1.0
best_cfg = None
best_ev = None
best_model_f32 = None
for cfg in tune_cfgs:
    t0 = time.perf_counter()
    m = NeuralNetwork(
        cfg["dims"], cfg["acts"], initialization=cfg["init"], optimizer=cfg["opt"],
        learning_rate=cfg["lr"], l2_lambda=cfg["l2"], dropout_rate=cfg["drop"],
        seed=SEED, dtype=np.float32, class_names=class_names,
    )
    h = m.fit(
        X_tr, y_tr, X_val=X_va, y_val=y_va, epochs=40, batch_size=cfg["bs"],
        early_stopping=True, patience=6, eval_batch_size=2048,
    )
    train_sec = time.perf_counter() - t0
    ev, eng_f1, pa3_f1, inf_sec = score_model(m)
    row = {
        "config": cfg["name"], "dims": str(cfg["dims"]), "best_epoch": m.best_epoch,
        "epochs_run": len(h["epoch"]), "val_acc": round(ev["accuracy"], 4),
        "val_macro_f1": round(ev["macro_f1"], 4), "val_eng_f1": round(eng_f1, 4),
        "val_pa3_f1": round(pa3_f1, 4), "val_roc_auc_ovr": round(float(ev["roc_auc_ovr_macro"]), 4),
        "val_loss": round(float(m.best_val_loss), 4), "train_sec": round(train_sec, 3), "inf_sec": round(inf_sec, 5),
    }
    tune_rows.append(row)
    print(f"  {cfg['name']:36s} ep={row['epochs_run']:2d} (best={row['best_epoch']:2d}) acc={row['val_acc']:.4f} f1={row['val_macro_f1']:.4f} eng={row['val_eng_f1']:.4f} auc={row['val_roc_auc_ovr']:.4f} t={row['train_sec']:.2f}s")
    if ev["macro_f1"] > best_f1:
        best_f1 = ev["macro_f1"]
        best_cfg = cfg
        best_ev = ev
        best_model_f32 = m

pd.DataFrame(tune_rows).sort_values("val_macro_f1", ascending=False).to_csv(TABLES / "language_dnn_tuning.csv", index=False)

# 5. float64 vs float32 precision profiling on best winner
print("\n--- Precision Profiling (float64 vs float32) ---")
X_tr64 = np.asarray(b.X_train, dtype=np.float64)
X_va64 = np.asarray(b.X_val, dtype=np.float64)
m64 = NeuralNetwork(
    best_cfg["dims"], best_cfg["acts"], initialization=best_cfg["init"], optimizer=best_cfg["opt"],
    learning_rate=best_cfg["lr"], l2_lambda=best_cfg["l2"], dropout_rate=best_cfg["drop"],
    seed=SEED, dtype=np.float64, class_names=class_names,
)
t0 = time.perf_counter()
m64.fit(X_tr64, y_tr, X_val=X_va64, y_val=y_va, epochs=40, batch_size=best_cfg["bs"], early_stopping=True, patience=6, eval_batch_size=2048)
tr64 = time.perf_counter() - t0
t1 = time.perf_counter()
p64 = m64.predict_proba(X_va64, batch_size=1024)
inf64 = time.perf_counter() - t1
pred64 = np.argmax(p64, axis=1)
ev64 = evaluate_predictions(y_va, pred64, p64, class_names)

t1 = time.perf_counter()
p32 = best_model_f32.predict_proba(X_va, batch_size=1024)
inf32 = time.perf_counter() - t1
pred32 = np.argmax(p32, axis=1)
ev32 = evaluate_predictions(y_va, pred32, p32, class_names)
disagree = float(np.mean(pred64 != pred32))

tr32 = next(r["train_sec"] for r in tune_rows if r["config"] == best_cfg["name"])
prec_df = pd.DataFrame([
    {"dtype": "float64", "dims": str(best_cfg["dims"]), "param_bytes": sum(v.nbytes for v in m64.parameters.values()), "train_sec": round(tr64, 3), "inf_sec": round(inf64, 5), "best_epoch": m64.best_epoch, "val_acc": round(ev64["accuracy"], 4), "val_macro_f1": round(ev64["macro_f1"], 4), "disagree_vs_f64": 0.0},
    {"dtype": "float32", "dims": str(best_cfg["dims"]), "param_bytes": sum(v.nbytes for v in best_model_f32.parameters.values()), "train_sec": round(tr32, 3), "inf_sec": round(inf32, 5), "best_epoch": best_model_f32.best_epoch, "val_acc": round(ev32["accuracy"], 4), "val_macro_f1": round(ev32["macro_f1"], 4), "disagree_vs_f64": round(disagree, 5)},
])
prec_df.to_csv(TABLES / "language_dnn_precision.csv", index=False)
print(prec_df.to_string(index=False))

# Save best checkpoint (float32 compact)
best_model_f32.save(MODELS / "language_dnn_svd_best")

plot_confusion_matrix(
    best_ev["confusion_matrix"], class_names,
    title=f"Language ID Best NumPy DNN (hybrid_svd): {best_cfg['name']}",
    save_path=FIGS / "language_dnn_best_cm.png",
)

# ML vs DNN comparison plot (val)
ml_f1 = pd.read_csv(TABLES / "language_ml_val_all_reps.csv").set_index(
    ["representation", "model"]
)["val_macro_f1"]
comp = {
    "GaussianNB (hybrid_svd)": ml_f1.loc["hybrid_svd", "GaussianNB"],
    "RandomForest (hybrid_svd)": ml_f1.loc["hybrid_svd", "RandomForest_100_d25"],
    "LinearSVC (hybrid_svd)": ml_f1.loc["hybrid_svd", "LinearSVC_C1"],
    "NumPy DNN (hybrid_svd, best)": round(best_ev["macro_f1"], 4),
    "LinearSVC (hybrid 40k)": ml_f1.loc["hybrid", "LinearSVC_C1"],
}
plot_model_comparison(
    comp, metric_name="Val Macro F1",
    title="Language ID (val): ML Baselines vs Pure-NumPy DNN",
    save_path=FIGS / "language_ml_vs_dnn.png",
)

print(f"\nBEST LANGUAGE NUMPY DNN (hybrid_svd, val): {best_cfg['name']} | acc={best_ev['accuracy']:.4f} macro_f1={best_ev['macro_f1']:.4f} auc={best_ev['roc_auc_ovr_macro']:.4f}")
print("Saved language_dnn_*.csv, checkpoint, and plots.")
