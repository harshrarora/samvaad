"""Real Experiment Run 1B (VAL ONLY): Grievance Pure-NumPy DNN Suite (8 classes).

Uses hybrid/svd (128d continuous). Does NOT touch test split.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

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
    plot_timing_comparison,
)
from src.nn import (
    NeuralNetwork,
    SUPPORTED_OPTIMIZERS,
    copy_parameters,
    initialize_parameters,
    one_hot_encode,
    random_search,
)

HANDOVER = REPO_ROOT / "handover"
TABLES = REPO_ROOT / "results" / "tables"
FIGS = REPO_ROOT / "results" / "figures"
MODELS = REPO_ROOT / "results" / "models"
SEED = 42

b = load_handover_bundle(HANDOVER, task="grievance", representation="hybrid", reduction="svd")
n_in = b.X_train.shape[1]
n_out = len(b.class_names)
base_dims = [n_in, 64, 32, n_out]
base_params = initialize_parameters(base_dims, method="he", seed=SEED, dtype=np.float64)
EPOCHS = 50
BATCH_SIZE = 32

print(f"=== GRIEVANCE NUMPY DNN SUITE (VAL ONLY) | dim={n_in}, classes={n_out} ===")

# 1. All 6 optimizers from identical deep-copied weights
lr_map = {
    "batch_gd": 0.2,
    "sgd": 0.005,
    "mini_batch_gd": 0.05,
    "momentum": 0.05,
    "rmsprop": 0.002,
    "adam": 0.005,
}
opt_histories = {}
opt_rows = []
for opt_name in SUPPORTED_OPTIMIZERS:
    # Keep SGD fast and honest: 20 epochs for sgd (36,000 updates!), 50 for others
    ep = 20 if opt_name == "sgd" else EPOCHS
    m = NeuralNetwork(
        base_dims,
        ["relu", "relu", "softmax"],
        optimizer=opt_name,
        learning_rate=lr_map[opt_name],
        seed=SEED,
        initial_parameters=copy_parameters(base_params),
    )
    h = m.fit(b.X_train, b.y_train, X_val=b.X_val, y_val=b.y_val, epochs=ep, batch_size=BATCH_SIZE)
    opt_histories[opt_name] = h
    ev = evaluate_predictions(b.y_val, m.predict(b.X_val), m.predict_proba(b.X_val), b.class_names)
    row = {
        "optimizer": opt_name,
        "lr": lr_map[opt_name],
        "epochs": ep,
        "updates": m.total_updates,
        "final_train_loss": round(h["train_data_loss"][-1], 4),
        "final_val_loss": round(h["val_loss"][-1], 4),
        "val_acc": round(ev["accuracy"], 4),
        "val_macro_f1": round(ev["macro_f1"], 4),
        "elapsed_sec": round(h["elapsed_sec"][-1], 3),
        "nonfinite_steps": int(sum(h["nonfinite_steps"])),
    }
    opt_rows.append(row)
    print(f"  opt={opt_name:14s} ep={ep:2d} upd={row['updates']:5d} val_f1={row['val_macro_f1']:.4f} val_loss={row['final_val_loss']:.4f} time={row['elapsed_sec']:.2f}s")

# Compare limited progress on both splits with the unregularized Adam curve in section 5.
plot_overfitting_curve(
    opt_histories["batch_gd"],
    title="Grievance · Full-batch GD, one update per epoch",
    save_path=FIGS / "grievance_dnn_full_batch_loss.png",
)
df_opt = pd.DataFrame(opt_rows)
df_opt.to_csv(TABLES / "grievance_dnn_optimizers.csv", index=False)
plot_curves_comparison(
    opt_histories,
    metric="train_data_loss",
    ylabel="Train Data Loss",
    title="Grievance DNN: All 6 Optimizers (Identical Initial Weights)",
    save_path=FIGS / "grievance_dnn_optimizers.png",
)
# Also mandatory 3-curve plot (Mini-Batch GD, Momentum, Adam)
plot_curves_comparison(
    {k: opt_histories[k] for k in ("mini_batch_gd", "momentum", "adam")},
    metric="val_loss",
    ylabel="Validation Loss",
    title="Grievance DNN: Mini-Batch GD vs Momentum vs Adam (val)",
    save_path=FIGS / "grievance_dnn_opt_3way.png",
)

# 2. Activation function comparison
act_histories = {}
act_rows = []
for act in ("sigmoid", "tanh", "relu", "leaky_relu"):
    init = "he" if "relu" in act else "xavier"
    m = NeuralNetwork(base_dims, [act, act, "softmax"], initialization=init, optimizer="adam", learning_rate=0.005, seed=SEED)
    h = m.fit(b.X_train, b.y_train, b.X_val, b.y_val, epochs=EPOCHS, batch_size=BATCH_SIZE)
    act_histories[act] = h
    ev = evaluate_predictions(b.y_val, m.predict(b.X_val), m.predict_proba(b.X_val), b.class_names)
    act_rows.append({"activation": act, "init": init, "val_acc": round(ev["accuracy"], 4), "val_macro_f1": round(ev["macro_f1"], 4), "val_loss": round(h["val_loss"][-1], 4)})
pd.DataFrame(act_rows).to_csv(TABLES / "grievance_dnn_activations.csv", index=False)
plot_curves_comparison(
    act_histories,
    metric="val_loss",
    ylabel="Validation Loss",
    title="Grievance DNN: Activation Comparison (val)",
    save_path=FIGS / "grievance_dnn_activations.png",
)
print("Activations:", act_rows)

# 3. Learning rate comparison
lr_histories = {}
for lr in (0.1, 0.01, 0.001, 0.0001):
    m = NeuralNetwork(base_dims, ["relu", "relu", "softmax"], optimizer="adam", learning_rate=lr, seed=SEED, initial_parameters=copy_parameters(base_params))
    lr_histories[f"lr={lr}"] = m.fit(b.X_train, b.y_train, b.X_val, b.y_val, epochs=EPOCHS, batch_size=BATCH_SIZE)
plot_curves_comparison(
    lr_histories,
    metric="val_loss",
    ylabel="Validation Loss",
    title="Grievance DNN: Learning Rate Comparison (val)",
    save_path=FIGS / "grievance_dnn_learning_rates_val.png",
)

# 4. Batch size comparison
bs_histories = {}
for bs in (16, 32, 64, 128):
    m = NeuralNetwork(base_dims, ["relu", "relu", "softmax"], optimizer="adam", learning_rate=0.005, seed=SEED, initial_parameters=copy_parameters(base_params))
    bs_histories[f"batch={bs}"] = m.fit(b.X_train, b.y_train, b.X_val, b.y_val, epochs=EPOCHS, batch_size=bs)
plot_curves_comparison(
    bs_histories,
    metric="val_loss",
    ylabel="Validation Loss",
    title="Grievance DNN: Batch Size Comparison (val)",
    save_path=FIGS / "grievance_dnn_batch_sizes_val.png",
)

# 5. Four regularization methods separately vs unregularized control (100 epochs to show overfitting clearly)
reg_configs = {
    "none": dict(l1_lambda=0.0, l2_lambda=0.0, dropout_rate=0.0, early_stopping=False),
    "L1_0.005": dict(l1_lambda=0.005, l2_lambda=0.0, dropout_rate=0.0, early_stopping=False),
    "L2_0.05": dict(l1_lambda=0.0, l2_lambda=0.05, dropout_rate=0.0, early_stopping=False),
    "dropout_0.3": dict(l1_lambda=0.0, l2_lambda=0.0, dropout_rate=0.3, early_stopping=False),
    "early_stopping": dict(l1_lambda=0.0, l2_lambda=0.0, dropout_rate=0.0, early_stopping=True),
}
reg_rows = []
none_hist = None
for label, cfg in reg_configs.items():
    m = NeuralNetwork(
        base_dims,
        ["relu", "relu", "softmax"],
        optimizer="adam",
        learning_rate=0.005,
        l1_lambda=cfg["l1_lambda"],
        l2_lambda=cfg["l2_lambda"],
        dropout_rate=cfg["dropout_rate"],
        seed=SEED,
        initial_parameters=copy_parameters(base_params),
    )
    h = m.fit(
        b.X_train, b.y_train, b.X_val, b.y_val,
        epochs=100, batch_size=BATCH_SIZE,
        early_stopping=cfg["early_stopping"], patience=10,
    )
    if label == "none":
        none_hist = h
    ev = evaluate_predictions(b.y_val, m.predict(b.X_val), m.predict_proba(b.X_val), b.class_names)
    idx = h["epoch"].index(m.best_epoch) if cfg["early_stopping"] else -1
    reg_rows.append({
        "setting": label,
        "epochs_run": len(h["epoch"]),
        "best_epoch": m.best_epoch,
        "evaluated_epoch": h["epoch"][idx],
        "train_acc": round(h["train_acc"][idx], 4),
        "val_acc": round(ev["accuracy"], 4),
        "val_macro_f1": round(ev["macro_f1"], 4),
        "val_loss": round(float(h["val_loss"][idx]), 4),
    })
df_reg = pd.DataFrame(reg_rows)
df_reg.to_csv(TABLES / "grievance_dnn_regularization_by_epoch.csv", index=False)
plot_overfitting_curve(
    none_hist,
    title="Grievance DNN: Train vs Val Loss (Unregularized, 100 Epochs)",
    save_path=FIGS / "grievance_dnn_overfitting.png",
)
plot_regularization(reg_rows, "grievance", FIGS / "grievance_dnn_regularization.png")
print("Regularization:\n", df_reg.to_string(index=False))

# 6. Custom validation hyperparameter search (bounded, Task 7 ranges)
space = {
    "num_hidden_layers": [1, 2, 3],
    "neurons_per_layer": [32, 64, 128],
    "learning_rate": [0.01, 0.005, 0.001],
    "batch_size": [16, 32, 64],
    "epochs": [50],
    "activation": ["tanh", "relu", "leaky_relu"],
    "initialization": ["xavier", "he"],
    "optimizer": ["adam", "momentum", "rmsprop"],
    "momentum_beta": [0.9],
}
best_trial, trials = random_search(
    b.X_train, b.y_train, b.X_val, b.y_val,
    n_output=n_out, search_space=space, n_trials=16,
    l2_lambda=0.05, early_stopping=True, patience=10, seed=SEED,
)
df_search = pd.DataFrame(trials).sort_values(["val_acc", "val_loss"], ascending=[False, True])
df_search.to_csv(TABLES / "grievance_dnn_tuning_by_epoch.csv", index=False)
print("\nBest validation tuning trial:", best_trial)

# 7. Train & save best tuned DNN in float64 and compare with float32
best_dims = [n_in] + [best_trial["neurons_per_layer"]] * best_trial["num_hidden_layers"] + [n_out]
best_acts = [best_trial["activation"]] * best_trial["num_hidden_layers"] + ["softmax"]
prec_rows = []
preds_dt = {}
saved_best = None
for dt in (np.float64, np.float32):
    m = NeuralNetwork(
        best_dims, best_acts,
        initialization=best_trial["initialization"],
        optimizer=best_trial["optimizer"],
        learning_rate=best_trial["learning_rate"],
        beta=best_trial["momentum_beta"],
        l2_lambda=0.05,
        seed=SEED, dtype=dt, class_names=b.class_names,
    )
    t0 = time.perf_counter()
    m.fit(b.X_train.astype(dt), b.y_train, b.X_val.astype(dt), b.y_val,
          epochs=80, batch_size=best_trial["batch_size"], early_stopping=True, patience=12)
    tr_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    p = m.predict(b.X_val.astype(dt))
    inf_s = time.perf_counter() - t1
    preds_dt[dt.__name__] = p
    ev = evaluate_predictions(b.y_val, p, m.predict_proba(b.X_val.astype(dt)), b.class_names)
    prec_rows.append({
        "dtype": dt.__name__,
        "dims": str(best_dims),
        "param_bytes": sum(v.nbytes for v in m.parameters.values()),
        "train_sec": round(tr_s, 4),
        "inf_sec": round(inf_s, 5),
        "best_epoch": m.best_epoch,
        "val_acc": round(ev["accuracy"], 4),
        "val_macro_f1": round(ev["macro_f1"], 4),
    })
    if dt is np.float64:
        saved_best = m
        plot_confusion_matrix(
            ev["confusion_matrix"], class_names=b.class_names,
            title="Grievance Best NumPy DNN CM (hybrid_svd, val)",
            save_path=FIGS / "grievance_dnn_best_cm.png",
        )

disagree = float(np.mean(preds_dt["float64"] != preds_dt["float32"]))
df_prec = pd.DataFrame(prec_rows)
df_prec["disagree_vs_f64"] = [0.0, round(disagree, 4)]
df_prec.to_csv(TABLES / "grievance_dnn_precision.csv", index=False)
saved_best.save(MODELS / "grievance_dnn_svd_best")
print("\nPrecision comparison:\n", df_prec.to_string(index=False))

# 8. ML vs DNN comparison plot (on grievance val)
df_ml = pd.read_csv(TABLES / "grievance_ml_val_all_reps.csv")
top_ml = df_ml.groupby("model", as_index=False).first().sort_values("val_macro_f1", ascending=False)
compare = {f"{r['model']} ({r['representation']})": r["val_macro_f1"] for _, r in top_ml.iterrows()}
compare["NumPy DNN (hybrid_svd)"] = float(df_prec.loc[df_prec["dtype"] == "float64", "val_macro_f1"].iloc[0])
plot_model_comparison(
    compare,
    metric_name="Validation Macro F1",
    title="Grievance: Traditional ML vs Pure-NumPy DNN (val)",
    save_path=FIGS / "grievance_ml_vs_dnn.png",
)
print("Saved all grievance DNN tables, plots, and checkpoint.")
