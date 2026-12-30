"""Real Experiment Run 1C (VAL ONLY): Grievance Pure-NumPy DNN on sparse char_tfidf.

Compares the validation scores of several pipelines. Architecture and optimizer
settings also differ, so this comparison cannot isolate a representation effect.

Does NOT touch test split. Uses float32 for memory/speed on 9,685 features.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data_loader import load_handover_bundle
from src.eval import (
    evaluate_predictions,
    plot_confusion_matrix,
    plot_curves_comparison,
    plot_model_comparison,
)
from src.nn import NeuralNetwork

HANDOVER = REPO_ROOT / "handover"
TABLES = REPO_ROOT / "results" / "tables"
FIGS = REPO_ROOT / "results" / "figures"
MODELS = REPO_ROOT / "results" / "models"
SEED = 42

b = load_handover_bundle(HANDOVER, task="grievance", representation="char_tfidf", reduction=None)
n_in = b.X_train.shape[1]
n_out = len(b.class_names)
print(f"=== GRIEVANCE NUMPY DNN ON SPARSE char_tfidf (VAL ONLY) | dim={n_in}, classes={n_out} ===")

configs = [
    {"name": "softmax_lin_adam_l2_0.001", "dims": [n_in, n_out], "acts": ["softmax"], "init": "xavier", "opt": "adam", "lr": 0.01, "l2": 0.001, "drop": 0.0, "bs": 64},
    {"name": "softmax_lin_adam_l2_0.01", "dims": [n_in, n_out], "acts": ["softmax"], "init": "xavier", "opt": "adam", "lr": 0.01, "l2": 0.01, "drop": 0.0, "bs": 64},
    {"name": "mlp32_relu_adam_l2_0.01", "dims": [n_in, 32, n_out], "acts": ["relu", "softmax"], "init": "he", "opt": "adam", "lr": 0.003, "l2": 0.01, "drop": 0.0, "bs": 64},
    {"name": "mlp64_relu_adam_l2_0.01", "dims": [n_in, 64, n_out], "acts": ["relu", "softmax"], "init": "he", "opt": "adam", "lr": 0.003, "l2": 0.01, "drop": 0.0, "bs": 64},
    {"name": "mlp64_relu_adam_l2_0.05", "dims": [n_in, 64, n_out], "acts": ["relu", "softmax"], "init": "he", "opt": "adam", "lr": 0.003, "l2": 0.05, "drop": 0.0, "bs": 64},
    {"name": "mlp64_relu_adam_l2_0.1", "dims": [n_in, 64, n_out], "acts": ["relu", "softmax"], "init": "he", "opt": "adam", "lr": 0.003, "l2": 0.1, "drop": 0.0, "bs": 64},
    {"name": "mlp64_relu_adam_l2_0.05_drop0.3", "dims": [n_in, 64, n_out], "acts": ["relu", "softmax"], "init": "he", "opt": "adam", "lr": 0.003, "l2": 0.05, "drop": 0.3, "bs": 64},
    {"name": "mlp64_relu_rmsprop_l2_0.05", "dims": [n_in, 64, n_out], "acts": ["relu", "softmax"], "init": "he", "opt": "rmsprop", "lr": 0.002, "l2": 0.05, "drop": 0.0, "bs": 64},
    {"name": "mlp128_relu_adam_l2_0.05_drop0.3", "dims": [n_in, 128, n_out], "acts": ["relu", "softmax"], "init": "he", "opt": "adam", "lr": 0.002, "l2": 0.05, "drop": 0.3, "bs": 64},
    {"name": "mlp64_tanh_adam_l2_0.05", "dims": [n_in, 64, n_out], "acts": ["tanh", "softmax"], "init": "xavier", "opt": "adam", "lr": 0.003, "l2": 0.05, "drop": 0.0, "bs": 64},
]

rows = []
histories = {}
best_f1 = -1.0
best_model = None
best_cfg = None
best_ev = None

for cfg in configs:
    t0 = time.perf_counter()
    m = NeuralNetwork(
        layer_dims=cfg["dims"],
        activations=cfg["acts"],
        initialization=cfg["init"],
        optimizer=cfg["opt"],
        learning_rate=cfg["lr"],
        l2_lambda=cfg["l2"],
        dropout_rate=cfg["drop"],
        seed=SEED,
        dtype=np.float32,
        class_names=b.class_names,
    )
    h = m.fit(
        b.X_train,
        b.y_train,
        X_val=b.X_val,
        y_val=b.y_val,
        epochs=40,
        batch_size=cfg["bs"],
        early_stopping=True,
        patience=8,
    )
    train_sec = time.perf_counter() - t0
    t1 = time.perf_counter()
    probs = m.predict_proba(b.X_val)
    inf_sec = time.perf_counter() - t1
    preds = np.argmax(probs, axis=1)
    ev = evaluate_predictions(b.y_val, preds, probs, b.class_names)
    param_bytes = sum(v.nbytes for v in m.parameters.values())
    row = {
        "config": cfg["name"],
        "layer_dims": str(cfg["dims"]),
        "activation": cfg["acts"][0],
        "optimizer": cfg["opt"],
        "lr": cfg["lr"],
        "l2": cfg["l2"],
        "dropout": cfg["drop"],
        "epochs_run": len(h["epoch"]),
        "best_epoch": m.best_epoch,
        "best_val_loss": round(float(m.best_val_loss), 4),
        "val_accuracy": round(ev["accuracy"], 4),
        "val_macro_f1": round(ev["macro_f1"], 4),
        "val_weighted_f1": round(ev["weighted_f1"], 4),
        "val_roc_auc_ovr": round(float(ev["roc_auc_ovr_macro"]), 4) if ev["roc_auc_ovr_macro"] is not None else None,
        "param_bytes": param_bytes,
        "train_sec": round(train_sec, 3),
        "inf_sec": round(inf_sec, 5),
        "nonfinite_steps": int(sum(h["nonfinite_steps"])),
    }
    rows.append(row)
    histories[cfg["name"]] = h
    print(
        f"  {cfg['name']:32s} ep={row['epochs_run']:2d} (best={row['best_epoch']:2d}) "
        f"acc={row['val_accuracy']:.4f} f1={row['val_macro_f1']:.4f} "
        f"auc={row['val_roc_auc_ovr']:.4f} loss={row['best_val_loss']:.4f} t={row['train_sec']:.2f}s"
    )
    if ev["macro_f1"] > best_f1:
        best_f1 = ev["macro_f1"]
        best_model = m
        best_cfg = cfg
        best_ev = ev

df = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False).reset_index(drop=True)
df.to_csv(TABLES / "grievance_dnn_char_val.csv", index=False)

# Save best checkpoint
best_model.save(MODELS / "grievance_dnn_char_best")

# Plots: top 4 val_loss curves + confusion matrix + char vs svd comparison
top_names = list(df["config"].head(4))
plot_curves_comparison(
    {k: histories[k] for k in top_names},
    metric="val_loss",
    ylabel="Validation Loss",
    title="Grievance NumPy DNN (char_tfidf): Top 4 Configs",
    save_path=FIGS / "grievance_dnn_char_curves.png",
)
plot_confusion_matrix(
    best_ev["confusion_matrix"],
    b.class_names,
    title=f"Grievance Best NumPy DNN on char_tfidf ({best_cfg['name']})",
    save_path=FIGS / "grievance_dnn_char_best_cm.png",
)

# Direct representation vs model-family summary plot
ml = pd.read_csv(TABLES / "grievance_ml_val_all_reps.csv").set_index(
    ["representation", "model"]
)
svd = pd.read_csv(TABLES / "grievance_dnn_precision.csv").set_index("dtype").loc["float64"]
comparison = [{"model": "NumPy DNN (hybrid_svd 128d)", "macro_f1": svd.val_macro_f1,
               "accuracy": svd.val_acc}]
for representation, model in [("hybrid_svd", "LinearSVC"), ("char_tfidf", "MultinomialNB"),
                              ("char_tfidf", "LinearSVC")]:
    score = ml.loc[(representation, model)]
    comparison.append({"model": f"{model} ({representation} {int(score.feature_dim)}d)",
                       "macro_f1": score.val_macro_f1, "accuracy": score.val_accuracy})
comparison.append({"model": "NumPy DNN (char_tfidf, best)", "macro_f1": round(best_ev["macro_f1"], 4),
                   "accuracy": round(best_ev["accuracy"], 4)})
comp_df = pd.DataFrame(comparison).sort_values("macro_f1", ascending=True)
comp_df.to_csv(TABLES / "grievance_rep_vs_family_val.csv", index=False)
plot_model_comparison(
    dict(zip(comp_df["model"], comp_df["macro_f1"])),
    metric_name="Macro F1",
    title="Grievance (val): Representation vs Model Family (Macro F1)",
    save_path=FIGS / "grievance_dnn_char_vs_svd.png",
)

print(f"\nBEST char_tfidf NumPy DNN: {best_cfg['name']} | acc={best_ev['accuracy']:.4f} macro_f1={best_ev['macro_f1']:.4f} auc={best_ev['roc_auc_ovr_macro']:.4f}")
print("Saved grievance_dnn_char_val.csv, grievance_rep_vs_family_val.csv, checkpoint, and 3 plots.")
