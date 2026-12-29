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

import numpy as np
import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ml.confidence import apply_confidence_policy

RESULTS_DIR = REPO_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = RESULTS_DIR / "models"


def _load_json(path: Path) -> dict | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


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
    min_prob = st.slider("Auto-route minimum probability", 0.30, 0.90, 0.50, 0.05)
    min_margin = st.slider("Auto-route minimum top-2 margin", 0.05, 0.50, 0.15, 0.05)
    max_entropy = st.slider("Auto-route maximum entropy (bits)", 0.50, 3.00, 2.00, 0.10)

    if st.button("Analyze message"):
        if not message.strip():
            st.warning("Please enter a message first.")
            return

        vectorizer_path = MODELS_DIR / "vectorizer.pkl"
        if not vectorizer_path.exists():
            st.info(
                "Fitted text vectorizer and model checkpoints are not saved in "
                "`results/models/` yet. Once your teammate hands over the finalized "
                "preprocessing pipeline and we run the training notebooks on real data, "
                "live predictions will appear here."
            )
            st.markdown("**Confidence policy dry preview (using an example ambiguous vector):**")
            example_depts = [
                "IT Services",
                "Placement",
                "Academics",
                "Finance",
                "Examination",
                "Hostel_Maintenance",
                "Mess_Food",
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
            st.info(
                "Model bundle detected in `results/models/`. Wire your finalized "
                "preprocessing adapter here after Task 1-3 handover."
            )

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
