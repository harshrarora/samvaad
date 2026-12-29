"""Extra Controlled Pure-NumPy DNN Ablations (VAL ONLY, Task 5 & Task 7).

Closes the remaining rubric-listed comparisons on grievance hybrid_svd (128d):
  1. Weight Initialization: Random vs Xavier vs He (tested with ReLU and Tanh)
  2. Momentum coefficient beta: 0.8 vs 0.9 vs 0.99
  3. Learning rate sweep CSV: 0.1, 0.01, 0.001, 0.0001
  4. Batch size sweep CSV: 16, 32, 64, 128

Does NOT touch test split.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data_loader import load_handover_bundle
from src.eval import evaluate_predictions, plot_curves_comparison
from src.nn import NeuralNetwork

HANDOVER = REPO_ROOT / "handover"
TABLES = REPO_ROOT / "results" / "tables"
FIGS = REPO_ROOT / "results" / "figures"
SEED = 42

b = load_handover_bundle(HANDOVER, task="grievance", representation="hybrid", reduction="svd")
dims = [b.X_train.shape[1], 64, 32, len(b.class_names)]
EPOCHS = 50

print(f"=== EXTRA CONTROLLED DNN ABLATIONS (VAL ONLY) | dims={dims} ===")

# 1. Weight Initialization: Random vs Xavier vs He (with ReLU and Tanh)
print("\n--- 1. Weight Initialization (Random vs Xavier vs He) ---")
init_rows = []
init_hists_relu = {}
for act in ("relu", "tanh"):
    for init in ("random", "xavier", "he"):
        m = NeuralNetwork(
            dims, [act, act, "softmax"], initialization=init, optimizer="adam",
            learning_rate=0.005, seed=SEED, dtype=np.float64, class_names=b.class_names,
        )
        h = m.fit(b.X_train, b.y_train, X_val=b.X_val, y_val=b.y_val, epochs=EPOCHS, batch_size=32)
        ev = evaluate_predictions(b.y_val, m.predict(b.X_val), m.predict_proba(b.X_val), b.class_names)
        if act == "relu":
            init_hists_relu[init] = h
        row = {
            "activation": act,
            "initialization": init,
            "final_train_loss": round(h["train_data_loss"][-1], 4),
            "final_val_loss": round(h["val_loss"][-1], 4),
            "val_accuracy": round(ev["accuracy"], 4),
            "val_macro_f1": round(ev["macro_f1"], 4),
            "elapsed_sec": round(h["elapsed_sec"][-1], 3),
        }
        init_rows.append(row)
        print(f"  act={act:5s} init={init:7s} tr_loss={row['final_train_loss']:.4f} val_loss={row['final_val_loss']:.4f} acc={row['val_accuracy']:.4f} f1={row['val_macro_f1']:.4f}")
pd.DataFrame(init_rows).to_csv(TABLES / "grievance_dnn_init.csv", index=False)
plot_curves_comparison(
    init_hists_relu, metric="train_data_loss", ylabel="Train Data Loss",
    title="Grievance DNN (ReLU): Weight Initialization (Random vs Xavier vs He)",
    save_path=FIGS / "grievance_dnn_init.png",
)

# 2. Momentum beta comparison: 0.8 vs 0.9 vs 0.99
print("\n--- 2. Momentum Coefficient (beta = 0.8, 0.9, 0.99) ---")
mom_rows = []
mom_hists = {}
for beta in (0.8, 0.9, 0.99):
    m = NeuralNetwork(
        dims, ["relu", "relu", "softmax"], initialization="he", optimizer="momentum",
        learning_rate=0.05, beta=beta, seed=SEED, dtype=np.float64, class_names=b.class_names,
    )
    h = m.fit(b.X_train, b.y_train, X_val=b.X_val, y_val=b.y_val, epochs=EPOCHS, batch_size=32)
    ev = evaluate_predictions(b.y_val, m.predict(b.X_val), m.predict_proba(b.X_val), b.class_names)
    mom_hists[f"beta={beta}"] = h
    row = {
        "beta": beta,
        "final_train_loss": round(h["train_data_loss"][-1], 4),
        "final_val_loss": round(h["val_loss"][-1], 4),
        "val_accuracy": round(ev["accuracy"], 4),
        "val_macro_f1": round(ev["macro_f1"], 4),
        "elapsed_sec": round(h["elapsed_sec"][-1], 3),
    }
    mom_rows.append(row)
    print(f"  beta={beta:.2f} tr_loss={row['final_train_loss']:.4f} val_loss={row['final_val_loss']:.4f} acc={row['val_accuracy']:.4f} f1={row['val_macro_f1']:.4f}")
pd.DataFrame(mom_rows).to_csv(TABLES / "grievance_dnn_momentum_beta.csv", index=False)
plot_curves_comparison(
    mom_hists, metric="train_data_loss", ylabel="Train Data Loss",
    title="Grievance DNN: Momentum Coefficient Comparison (beta=0.8, 0.9, 0.99)",
    save_path=FIGS / "grievance_dnn_momentum_beta.png",
)

# 3. Learning rate sweep CSV (rubric values: 0.1, 0.01, 0.001, 0.0001)
print("\n--- 3. Learning Rate Sweep (0.1, 0.01, 0.001, 0.0001) ---")
lr_rows = []
lr_hists = {}
for lr in (0.1, 0.01, 0.001, 0.0001):
    m = NeuralNetwork(
        dims, ["relu", "relu", "softmax"], initialization="he", optimizer="adam",
        learning_rate=lr, seed=SEED, dtype=np.float64, class_names=b.class_names,
    )
    h = m.fit(b.X_train, b.y_train, X_val=b.X_val, y_val=b.y_val, epochs=EPOCHS, batch_size=32)
    ev = evaluate_predictions(b.y_val, m.predict(b.X_val), m.predict_proba(b.X_val), b.class_names)
    lr_hists[f"lr={lr}"] = h
    row = {
        "learning_rate": lr,
        "final_train_loss": round(h["train_data_loss"][-1], 4),
        "final_val_loss": round(h["val_loss"][-1], 4),
        "val_accuracy": round(ev["accuracy"], 4),
        "val_macro_f1": round(ev["macro_f1"], 4),
        "nonfinite_steps": int(sum(h["nonfinite_steps"])),
        "elapsed_sec": round(h["elapsed_sec"][-1], 3),
    }
    lr_rows.append(row)
    print(f"  lr={lr:<6g} tr_loss={row['final_train_loss']:.4f} val_loss={row['final_val_loss']:.4f} acc={row['val_accuracy']:.4f} f1={row['val_macro_f1']:.4f}")
pd.DataFrame(lr_rows).to_csv(TABLES / "grievance_dnn_lr.csv", index=False)
plot_curves_comparison(
    lr_hists, metric="train_data_loss", ylabel="Train Data Loss",
    title="Grievance DNN: Learning Rate Sweep (Adam)",
    save_path=FIGS / "grievance_dnn_learning_rates.png",
)

# 4. Batch size sweep CSV (rubric values: 16, 32, 64, 128)
print("\n--- 4. Batch Size Sweep (16, 32, 64, 128) ---")
bs_rows = []
bs_hists = {}
for bs in (16, 32, 64, 128):
    m = NeuralNetwork(
        dims, ["relu", "relu", "softmax"], initialization="he", optimizer="adam",
        learning_rate=0.005, seed=SEED, dtype=np.float64, class_names=b.class_names,
    )
    h = m.fit(b.X_train, b.y_train, X_val=b.X_val, y_val=b.y_val, epochs=EPOCHS, batch_size=bs)
    ev = evaluate_predictions(b.y_val, m.predict(b.X_val), m.predict_proba(b.X_val), b.class_names)
    bs_hists[f"bs={bs}"] = h
    row = {
        "batch_size": bs,
        "updates": m.total_updates,
        "final_train_loss": round(h["train_data_loss"][-1], 4),
        "final_val_loss": round(h["val_loss"][-1], 4),
        "val_accuracy": round(ev["accuracy"], 4),
        "val_macro_f1": round(ev["macro_f1"], 4),
        "elapsed_sec": round(h["elapsed_sec"][-1], 3),
    }
    bs_rows.append(row)
    print(f"  bs={bs:3d} upd={row['updates']:4d} tr_loss={row['final_train_loss']:.4f} val_loss={row['final_val_loss']:.4f} acc={row['val_accuracy']:.4f} f1={row['val_macro_f1']:.4f} t={row['elapsed_sec']:.2f}s")
pd.DataFrame(bs_rows).to_csv(TABLES / "grievance_dnn_batch.csv", index=False)
plot_curves_comparison(
    bs_hists, metric="train_data_loss", ylabel="Train Data Loss",
    title="Grievance DNN: Batch Size Sweep (Adam, lr=0.005)",
    save_path=FIGS / "grievance_dnn_batch_sizes.png",
)

print("\n=== ALL EXTRA DNN ABLATION CSVS & PLOTS SAVED ===")
