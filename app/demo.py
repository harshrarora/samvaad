"""Minimal local Streamlit demo for SAMVAAD (Blueprint p. 19).

Run with:
    streamlit run app/demo.py

This app never retrains models in the UI and never submits real grievances.
It displays saved tables/figures from results/ and reloads fitted artifacts
when present.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ml.confidence import apply_confidence_policy
from src.ml.routing import fuse_text_and_lang_probs
from src.nlp.samvaad_features import transform_features
from src.nlp.samvaad_normalization import normalize_route, universal_text
from src.nn import NeuralNetwork

RESULTS_DIR = REPO_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = RESULTS_DIR / "models"
PROC_DIR = REPO_ROOT / "handover" / "data" / "processed"


def _load_json(path: Path) -> dict | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


@st.cache_resource
def _load_live_bundle() -> dict | None:
    """Reload frozen Stage-1, Stage-2, pure-NumPy DNN, and preprocessing objects."""
    req = [
        PROC_DIR / "label_map.json",
        PROC_DIR / "features" / "language" / "full_transformers.joblib",
        PROC_DIR / "features" / "grievance" / "full_transformers.joblib",
        MODELS_DIR / "stage1_lang_linearsvc.joblib",
        MODELS_DIR / "stage2_griev_fusion_linearsvc.joblib",
        MODELS_DIR / "grievance_dnn_char_best.json",
        MODELS_DIR / "grievance_dnn_char_best.npz",
    ]
    if not all(p.exists() for p in req):
        return None
    label_map = json.loads((PROC_DIR / "label_map.json").read_text(encoding="utf-8"))
    return {
        "lang_names": [str(c) for c in label_map["language_order"]],
        "dept_names": [str(c) for c in label_map["department_order"]],
        "tf_lang": joblib.load(PROC_DIR / "features" / "language" / "full_transformers.joblib"),
        "tf_griev": joblib.load(PROC_DIR / "features" / "grievance" / "full_transformers.joblib"),
        "stage1_svc": joblib.load(MODELS_DIR / "stage1_lang_linearsvc.joblib"),
        "stage2_fusion": joblib.load(MODELS_DIR / "stage2_griev_fusion_linearsvc.joblib"),
        "griev_dnn": NeuralNetwork.load(MODELS_DIR / "grievance_dnn_char_best"),
    }


def _analyze_live(message: str, bundle: dict, min_prob: float, min_margin: float, max_entropy: float) -> dict:
    """Run full SAMVAAD pipeline: Stage-1 LID -> Hard Route -> Stage-2 ML & NumPy DNN -> Stage-3 policy."""
    lang_names = bundle["lang_names"]
    dept_names = bundle["dept_names"]

    univ_msg = universal_text(message)
    X_lang = transform_features(bundle["tf_lang"], [univ_msg])["hybrid"]
    p_lang = bundle["stage1_svc"].predict_proba(X_lang)
    pred_lang_id = int(np.argmax(p_lang[0]))
    pred_lang = lang_names[pred_lang_id]

    routed_msg, edits = normalize_route(message, pred_lang_id, return_edits=True)
    X_griev = transform_features(bundle["tf_griev"], [routed_msg])["char_tfidf"]
    X_fusion = fuse_text_and_lang_probs(X_griev, p_lang)

    p_svc = bundle["stage2_fusion"].predict_proba(X_fusion)
    pred_svc = int(np.argmax(p_svc[0]))

    p_dnn = bundle["griev_dnn"].predict_proba(X_griev)
    decision = apply_confidence_policy(
        p_dnn,
        dept_names,
        min_prob=min_prob,
        min_margin=min_margin,
        max_entropy=max_entropy,
        alt_preds=np.array([pred_svc]),
    )[0]

    return {
        "universal_text": univ_msg,
        "routed_text": routed_msg,
        "edits": edits,
        "pred_lang": pred_lang,
        "p_lang": p_lang[0],
        "pred_dept_fusion": dept_names[pred_svc],
        "p_fusion": p_svc[0],
        "p_dnn": p_dnn[0],
        "decision": decision,
    }


def _render_student_view() -> None:
    st.subheader("Student Grievance Preview")
    st.caption(
        "Coursework demo only. No real complaint is filed, and raw softmax scores "
        "should not be treated as guaranteed confidence."
    )

    message = st.text_area(
        "Enter a short campus grievance message",
        placeholder="e.g. sir kal se placement portal pe login nhi ho rha aur company registration aaj close ho jayegi",
        height=100,
    )
    min_prob = st.slider("Auto-route minimum probability", 0.20, 0.90, 0.30, 0.05)
    min_margin = st.slider("Auto-route minimum top-2 margin", 0.05, 0.50, 0.10, 0.05)
    max_entropy = st.slider("Auto-route maximum entropy (bits)", 0.50, 3.00, 3.00, 0.10)

    if st.button("Analyze message"):
        if not message.strip():
            st.warning("Please enter a message first.")
            return

        bundle = _load_live_bundle()
        if bundle is None:
            st.info(
                "Fitted live artifacts were not found in `results/models/` or `handover/`. "
                "Showing a dry confidence-policy preview instead."
            )
            example_depts = [
                "IT Services",
                "Placement",
                "Academics",
                "Finance",
                "Examination",
                "Hostel & Maintenance",
                "Mess & Food Services",
                "Library",
            ]
            example_probs = np.array([[0.36, 0.32, 0.20, 0.04, 0.02, 0.02, 0.02, 0.02]])
            decision = apply_confidence_policy(
                example_probs,
                example_depts,
                min_prob=min_prob,
                min_margin=min_margin,
                max_entropy=max_entropy,
            )[0]
            st.write(
                f"Action: `{decision['action']}` | "
                f"Top-2: `{decision['alternatives']}` | "
                f"Entropy: `{decision['entropy']:.2f}` bits | "
                f"Margin: `{decision['margin']:.2f}`"
            )
            if decision["prompt"]:
                st.warning(decision["prompt"])
        else:
            out = _analyze_live(message, bundle, min_prob, min_margin, max_entropy)
            dec = out["decision"]
            c1, c2, c3 = st.columns(3)
            c1.metric("Stage-1 Language", out["pred_lang"], f"{float(np.max(out['p_lang'])):.1%} conf")
            c2.metric("V3 Fusion LinearSVC", out["pred_dept_fusion"], f"{float(np.max(out['p_fusion'])):.1%} conf")
            c3.metric("Pure-NumPy DNN (char)", dec["predicted_department"], f"{dec['max_prob']:.1%} conf")

            st.write(
                f"**Stage-3 Action:** `{dec['action']}` | "
                f"**Margin:** `{dec['margin']:.3f}` | "
                f"**Entropy:** `{dec['entropy']:.2f}` bits | "
                f"**ML/DNN Disagreement:** `{dec['disagreement']}`"
            )
            if dec["prompt"]:
                st.warning(dec["prompt"])
            else:
                st.success(f"Auto-routed to **{dec['predicted_department']}**.")

            if out["edits"]:
                st.info(f"Language-routed text: `{out['routed_text']}` | Edits: `{out['edits']}`")
            else:
                st.caption(f"Normalized text: `{out['routed_text']}` (0 route edits triggered)")

            prob_df = pd.DataFrame({
                "Department": bundle["dept_names"],
                "NumPy DNN Prob": np.round(out["p_dnn"], 4),
                "V3 Fusion LinearSVC Prob": np.round(out["p_fusion"], 4),
            }).sort_values("NumPy DNN Prob", ascending=False)
            st.dataframe(prob_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.caption("Feedback controls (demo only)")
    c1, c2, c3 = st.columns(3)
    c1.button("Confirm department", disabled=True)
    c2.button("Change", disabled=True)
    c3.button("Ask for help", disabled=True)


def _render_research_view() -> None:
    st.subheader("Research View: Saved Experiment Results")
    st.caption("Displays saved tables and plots from `results/`. Nothing is retrained here.")

    tables = sorted(TABLES_DIR.glob("*.csv")) if TABLES_DIR.exists() else []
    figures = sorted(FIGURES_DIR.glob("*.png")) if FIGURES_DIR.exists() else []
    meta = _load_json(MODELS_DIR / "run_summary.json")

    if meta:
        st.json(meta)

    if not tables and not figures:
        st.info(
            "No real experiment outputs found in `results/tables/` or `results/figures/` yet. "
            "Run `notebooks/02_ml_baselines.ipynb` and `notebooks/03_dnn_scratch.ipynb` with "
            "`USE_SYNTHETIC_FIXTURE = False` once the finalized dataset is in `data/processed/`."
        )
        return

    if tables:
        st.markdown("### Saved Result Tables")
        choice = st.selectbox("Select table", [t.name for t in tables])
        df = pd.read_csv(TABLES_DIR / choice)
        st.dataframe(df, use_container_width=True)

    if figures:
        st.markdown("### Saved Figures")
        cols = st.columns(2)
        for i, fig_path in enumerate(figures):
            with cols[i % 2]:
                st.image(str(fig_path), caption=fig_path.stem, use_container_width=True)


def main() -> None:
    st.set_page_config(page_title="SAMVAAD Demo", layout="wide")
    st.title("SAMVAAD")
    st.write("System for Multilingual Grievance Analysis and Intelligent Routing (UCS551)")

    tab_student, tab_research = st.tabs(["Student View", "Research View"])
    with tab_student:
        _render_student_view()
    with tab_research:
        _render_research_view()


if __name__ == "__main__":
    main()
