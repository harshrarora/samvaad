"""Stage-3 uncertainty estimation and clarification policy (Blueprint p. 12).

Uses five signals from the Blueprint:
  1. Max probability
  2. Top-two margin
  3. Shannon entropy H(p) = -sum p_i log2(p_i)
  4. Calibration (Expected Calibration Error across validation bins)
  5. Model disagreement (optional secondary predictor)

All review thresholds are chosen on validation data only.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def shannon_entropy(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Compute base-2 Shannon entropy H(p) = -sum p_i log2(p_i) per row."""
    p = np.asarray(probs, dtype=np.float64)
    p_safe = np.clip(p, eps, 1.0)
    return -np.sum(np.where(p > 0.0, p * np.log2(p_safe), 0.0), axis=1)


def uncertainty_signals(
    probs: np.ndarray,
    primary_preds: np.ndarray | None = None,
    alt_preds: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute max prob, top-2 margin, entropy, and optional model disagreement."""
    p = np.asarray(probs, dtype=np.float64)
    sorted_p = np.sort(p, axis=1)
    max_prob = sorted_p[:, -1]
    second_prob = sorted_p[:, -2] if p.shape[1] >= 2 else np.zeros_like(max_prob)
    margin = max_prob - second_prob
    entropy = shannon_entropy(p)

    out: dict[str, np.ndarray] = {
        "max_prob": max_prob,
        "margin": margin,
        "entropy": entropy,
    }
    if alt_preds is not None:
        base = np.argmax(p, axis=1) if primary_preds is None else np.asarray(primary_preds)
        out["disagreement"] = (base != np.asarray(alt_preds)).astype(np.int64)
    return out


def compute_calibration_ece(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute Expected Calibration Error (ECE) and per-bin accuracy vs confidence."""
    yt = np.asarray(y_true)
    p = np.asarray(probs, dtype=np.float64)
    confidences = np.max(p, axis=1)
    preds = np.argmax(p, axis=1)
    correct = (preds == yt).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins: list[dict[str, float]] = []
    n = len(yt)

    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        avg_conf = float(np.mean(confidences[mask]))
        avg_acc = float(np.mean(correct[mask]))
        ece += (count / n) * abs(avg_acc - avg_conf)
        bins.append(
            {
                "bin_low": float(lo),
                "bin_high": float(hi),
                "count": count,
                "avg_confidence": avg_conf,
                "avg_accuracy": avg_acc,
            }
        )

    return {"ece": float(ece), "bins": bins}


def select_review_thresholds(
    y_true_val: np.ndarray,
    probs_val: np.ndarray,
    min_prob_grid: list[float] | None = None,
    min_margin_grid: list[float] | None = None,
    max_entropy_grid: list[float] | None = None,
    target_accepted_acc: float = 0.9,
) -> dict[str, float]:
    """Pick validation thresholds maximizing coverage subject to accepted accuracy."""
    yt = np.asarray(y_true_val)
    p = np.asarray(probs_val, dtype=np.float64)
    sigs = uncertainty_signals(p)
    preds = np.argmax(p, axis=1)
    correct = preds == yt

    p_grid = min_prob_grid if min_prob_grid is not None else [0.3, 0.4, 0.5, 0.6, 0.7]
    m_grid = min_margin_grid if min_margin_grid is not None else [0.05, 0.1, 0.2, 0.3]
    e_grid = max_entropy_grid if max_entropy_grid is not None else [1.0, 1.5, 2.0, 2.5, 3.0]

    best: dict[str, float] | None = None
    fallback: dict[str, float] | None = None

    for mp in p_grid:
        for mm in m_grid:
            for me in e_grid:
                accepted = (
                    (sigs["max_prob"] >= mp)
                    & (sigs["margin"] >= mm)
                    & (sigs["entropy"] <= me)
                )
                cov = float(np.mean(accepted))
                if cov == 0.0:
                    continue
                acc = float(np.mean(correct[accepted]))
                cand = {
                    "min_prob": float(mp),
                    "min_margin": float(mm),
                    "max_entropy": float(me),
                    "coverage": cov,
                    "accepted_accuracy": acc,
                }
                if fallback is None or (acc, cov) > (fallback["accepted_accuracy"], fallback["coverage"]):
                    fallback = cand
                if acc >= target_accepted_acc:
                    if best is None or (cov, acc) > (best["coverage"], best["accepted_accuracy"]):
                        best = cand

    return best if best is not None else (
        fallback if fallback is not None else {
            "min_prob": 0.5,
            "min_margin": 0.15,
            "max_entropy": 2.0,
            "coverage": 0.0,
            "accepted_accuracy": 0.0,
        }
    )


def _clarification_prompt(top_depts: list[str]) -> str:
    joined = " ".join(d.lower() for d in top_depts)
    if "it" in joined and ("placement" in joined or "academics" in joined):
        return (
            "Which portal are you using? (campus login, company registration, "
            "course registration, payments, or another service)"
        )
    return (
        f"Your message could relate to {top_depts[0]} or {top_depts[1]}. "
        "Could you share which specific office or service you need help with?"
    )


def apply_confidence_policy(
    probs: np.ndarray,
    dept_names: list[str],
    min_prob: float = 0.5,
    min_margin: float = 0.15,
    max_entropy: float = 2.0,
    alt_preds: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Classify each prediction as 'auto_route' or 'clarify' with top-2 options."""
    p = np.asarray(probs, dtype=np.float64)
    sigs = uncertainty_signals(p, alt_preds=alt_preds)
    order = np.argsort(-p, axis=1)

    decisions: list[dict[str, Any]] = []
    for i in range(p.shape[0]):
        top1_idx = int(order[i, 0])
        top2_idx = int(order[i, 1]) if p.shape[1] >= 2 else top1_idx
        top1_name = dept_names[top1_idx]
        top2_name = dept_names[top2_idx]

        disagree = bool(sigs["disagreement"][i]) if "disagreement" in sigs else False
        needs_clarification = (
            sigs["max_prob"][i] < min_prob
            or sigs["margin"][i] < min_margin
            or sigs["entropy"][i] > max_entropy
            or disagree
        )

        decisions.append(
            {
                "action": "clarify" if needs_clarification else "auto_route",
                "predicted_department": top1_name,
                "alternatives": [top1_name, top2_name],
                "max_prob": float(sigs["max_prob"][i]),
                "margin": float(sigs["margin"][i]),
                "entropy": float(sigs["entropy"][i]),
                "disagreement": disagree,
                "prompt": _clarification_prompt([top1_name, top2_name]) if needs_clarification else None,
            }
        )

    return decisions
