"""Real Experiment Run 1 (VAL ONLY): Grievance Routing (8 classes, 1800 train / 415 val).

Does NOT touch the test split. Saves all tables, figures, and checkpoints to results/.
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
from src.eval import (
    evaluate_predictions,
    plot_class_distribution,
    plot_confusion_matrix,
    plot_curves_comparison,
    plot_model_comparison,
    plot_overfitting_curve,
    plot_timing_comparison,
)
from src.ml import run_all_baselines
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
for d in (TABLES, FIGS, MODELS):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42

print("=== 1. GRIEVANCE ML BASELINES (VAL ONLY, GROUPED TRAIN CV) ===")
rep_configs = [
    ("bow", None),
    ("word_tfidf", None),
    ("char_tfidf", None),
    ("hybrid", None),
    ("hybrid", "chi2"),
    ("hybrid", "svd"),
    ("statistical", "pca"),
]

all_ml_rows = []
best_ml_overall = None
best_ml_metrics = None

for rep, red in rep_configs:
    tag = f"{rep}_{red}" if red else rep
    b = load_handover_bundle(HANDOVER, task="grievance", representation=rep, reduction=red)
    if rep == "hybrid" and red is None:
        unique, cnts = np.unique(b.y_train, return_counts=True)
        counts = {b.class_names[int(c)]: int(n) for c, n in zip(unique, cnts)}
        plot_class_distribution(
            counts,
            title="Grievance Train Class Distribution (n=1800)",
            save_path=FIGS / "grievance_class_dist.png",
        )

    results = run_all_baselines(
        b.X_train,
        b.y_train,
        b.X_val,
        b.y_val,
        groups_train=b.groups_train,
        feature_mode=b.feature_mode,
        cv_splits=3,
        scoring="f1_macro",
        seed=SEED,
        include_optional=True,
    )
    print(f"\n[{tag}] mode={b.feature_mode}, dim={b.X_train.shape[1]}")
    for r in results:
        m = evaluate_predictions(
            b.y_val,
            r["y_pred"],
            y_proba=r["y_proba"],
            class_names=b.class_names,
            train_time_sec=r["train_time_sec"],
            inference_time_sec=r["inference_time_sec"],
        )
        row = {
            "representation": tag,
            "feature_dim": b.X_train.shape[1],
            "model": r["name"],
            "cv_macro_f1": round(r["best_cv_score"], 4),
            "val_accuracy": round(m["accuracy"], 4),
            "val_macro_precision": round(m["macro_precision"], 4),
            "val_macro_recall": round(m["macro_recall"], 4),
            "val_macro_f1": round(m["macro_f1"], 4),
            "val_weighted_f1": round(m["weighted_f1"], 4),
            "val_roc_auc_ovr": None if m["roc_auc_ovr_macro"] is None else round(m["roc_auc_ovr_macro"], 4),
            "train_sec": round(r["train_time_sec"], 4),
            "inf_sec": round(r["inference_time_sec"], 5),
            "best_params": json.dumps(r["best_params"]),
        }
        all_ml_rows.append(row)
        print(f"  {r['name']:20s} cv_f1={row['cv_macro_f1']:.4f} val_acc={row['val_accuracy']:.4f} val_f1={row['val_macro_f1']:.4f} auc={row['val_roc_auc_ovr']}")
        if best_ml_overall is None or m["macro_f1"] > best_ml_overall["val_macro_f1"]:
            best_ml_overall = row
            best_ml_metrics = m

df_ml = pd.DataFrame(all_ml_rows).sort_values("val_macro_f1", ascending=False)
df_ml.to_csv(TABLES / "grievance_ml_val_all_reps.csv", index=False)

# Plot best score per model across all reps + confusion matrix of top model
top_per_model = df_ml.groupby("model", as_index=False).first().sort_values("val_macro_f1", ascending=False)
plot_model_comparison(
    {f"{r['model']} ({r['representation']})": r["val_macro_f1"] for _, r in top_per_model.iterrows()},
    metric_name="Validation Macro F1",
    title="Grievance Traditional ML Best per Model (val)",
    save_path=FIGS / "grievance_ml_comparison.png",
)
plot_timing_comparison(
    dict(zip(top_per_model["model"], top_per_model["train_sec"])),
    dict(zip(top_per_model["model"], top_per_model["inf_sec"])),
    title="Grievance Traditional ML Runtime (Best Rep per Model)",
    save_path=FIGS / "grievance_ml_timing.png",
)
plot_confusion_matrix(
    best_ml_metrics["confusion_matrix"],
    class_names=load_handover_bundle(HANDOVER, "grievance", "hybrid", "svd").class_names,
    title=f"Grievance Best ML CM - {best_ml_overall['model']} ({best_ml_overall['representation']}, val)",
    save_path=FIGS / "grievance_ml_best_cm.png",
)
print(f"\nBEST GRIEVANCE ML (val): {best_ml_overall['model']} on {best_ml_overall['representation']} -> macro_f1={best_ml_overall['val_macro_f1']:.4f}")
print("Saved ML tables and plots.")
