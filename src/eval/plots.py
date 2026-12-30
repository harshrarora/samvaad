"""Matplotlib plotting helpers for UCS551 Task 9 reports and notebooks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save_fig(fig: plt.Figure, save_path: str | Path | None) -> plt.Figure:
    fig.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str] | None = None,
    title: str = "Confusion Matrix",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot a labelled confusion matrix heatmap using matplotlib."""
    labels = class_names if class_names is not None else [str(i) for i in range(cm.shape[0])]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)

    thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", color=color)

    return _save_fig(fig, save_path)


def plot_class_distribution(
    counts: dict[str, int],
    title: str = "Class Distribution",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot bar chart of sample counts per class."""
    names = list(counts.keys())
    values = [counts[k] for k in names]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(names, values, color="#3b6ea5")
    ax.bar_label(bars, padding=3, fontsize=9)
    ax.set_ylabel("Count")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    return _save_fig(fig, save_path)


def plot_curves_comparison(
    histories: dict[str, dict[str, list[Any]]],
    metric: str = "train_data_loss",
    xlabel: str = "Epoch",
    ylabel: str = "Loss",
    title: str = "Training Curve Comparison",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Overlay loss or accuracy curves across optimizers, activations, or LRs."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, hist in histories.items():
        x = hist.get("epoch", list(range(1, len(hist[metric]) + 1)))
        ax.plot(x, hist[metric], label=label, linewidth=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    return _save_fig(fig, save_path)


def plot_overfitting_curve(
    history: dict[str, list[Any]],
    title: str = "Training vs Validation Loss",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot train vs validation loss to diagnose bias/variance (DL-VI slide 3)."""
    epochs = history.get("epoch", list(range(1, len(history["train_data_loss"]) + 1)))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history["train_data_loss"], label="Train Loss", linewidth=2)
    if "val_loss" in history and any(np.isfinite(history["val_loss"])):
        ax.plot(epochs, history["val_loss"], label="Validation Loss", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    return _save_fig(fig, save_path)


def plot_model_comparison(
    scores: dict[str, float],
    metric_name: str = "Macro F1",
    title: str = "Model Comparison",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot a horizontal bar chart comparing ML baselines and DNN models."""
    names = list(scores.keys())
    vals = [scores[k] for k in names]
    fig, ax = plt.subplots(figsize=(8, max(4, 0.5 * len(names) + 1.5)))
    bars = ax.barh(names, vals, color="#4a8f6f")
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    ax.set_xlabel(metric_name)
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    return _save_fig(fig, save_path)


def plot_timing_comparison(
    train_times: dict[str, float],
    inference_times: dict[str, float],
    title: str = "Training and Inference Time Comparison",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Side-by-side bar chart for training and inference runtimes in seconds."""
    names = list(train_times.keys())
    tr = [train_times[k] for k in names]
    inf = [inference_times.get(k, 0.0) for k in names]
    x = np.arange(len(names))
    w = 0.38

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.bar(x - w / 2, tr, width=w, label="Train time (s)", color="#3b6ea5")
    ax.bar(x + w / 2, inf, width=w, label="Inference time (s)", color="#d9822b")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_ylabel("Seconds")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    return _save_fig(fig, save_path)


def plot_regularization(rows, task, save_path=None):
    """Show the evaluated checkpoint, accuracy gap, macro F1 and loss together."""
    settings = {
        "none": "None", "early_stopping": "Early stopping",
        "L2_0.001_plus_early_stopping": "L2 0.001 + early stopping",
    }
    title = {"language": "Language identification", "grievance": "Grievance routing"}[task]
    ink, muted, teal, blue = "#132d46", "#485f74", "#00766e", "#335698"
    fig, ax = plt.subplots(figsize=(11.4, 4.25))
    ax.set_xlim(0, 100)
    ax.set_ylim(-1.3, 6.35)
    ax.axis("off")

    def text(x, y, value, size=10, color=ink, weight="normal", align="left"):
        ax.text(x, y, value, va="center", ha=align, fontsize=size, color=color, weight=weight)

    text(0, 5.98, title + "  /  Regularization", 15, weight="bold")
    text(0, 5.35, "Scores use the evaluated epoch. Early stopping restores the lowest validation loss.", 10, muted)
    columns = [(0, "Setting"), (37, "Epoch / run"), (53, "Train acc."), (68, "Val. acc."),
               (85, "Val. macro F1"), (99, "Val. loss")]
    for x, label in columns:
        text(x, 4.54, label, 9, muted, "bold", "right" if x else "left")
    ax.hlines(4.12, 0, 100, color=ink, lw=1)
    for i, row in enumerate(rows):
        y = 3.64 - i * 0.86
        key = row["setting"]
        restored = key.endswith("early_stopping")
        epoch, total = int(row["evaluated_epoch"]), int(row["epochs_run"])
        if not 1 <= epoch <= total or epoch != (int(row["best_epoch"]) if restored else total):
            raise ValueError("Inconsistent evaluated epoch")
        if restored:
            ax.axhspan(y - .41, y + .41, color="#e2f4f0")
        text(.4, y, settings.get(key, key.replace("_", " ").capitalize()), 10)
        text(37, y, f"{epoch} / {total}", 10, teal if restored else ink, "bold", "right")
        for x, metric in [(53, "train_acc"), (68, "val_acc"), (85, "val_macro_f1"), (99, "val_loss")]:
            value = float(row[metric])
            best = ((metric == "val_macro_f1" and value == max(float(r[metric]) for r in rows))
                    or (metric == "val_loss" and value == min(float(r[metric]) for r in rows)))
            text(x, y, f"{value:.4f}", 10.5, blue if best else ink, "bold" if best else "normal", "right")
        ax.hlines(y - .43, 0, 100, color="#d6e3ea", lw=.75)
    text(0, -.88, "Shading marks the restored checkpoint. Bold scores mark the highest macro F1 and lowest loss.", 9, muted)
    return _save_fig(fig, save_path)
