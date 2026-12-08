"""
AML Transaction Monitoring Scenario Tuner — Streamlit Dashboard
===============================================================
Run:
    streamlit run app/dashboard.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT         = Path(__file__).resolve().parents[1]   # project root
PROJECTS_ROOT = ROOT.parents[1]                       # repo root/
sys.path.insert(0, str(PROJECTS_ROOT))

from shared.plot_theme import COLORS, apply_plotly_theme  # noqa: E402

st.set_page_config(
    page_title="AML TM Scenario Tuner",
    layout="wide",
    page_icon="🔎",
)
st.markdown(
    f"<style>.stApp {{ background-color: {COLORS['bg']}; color: {COLORS['text']}; }}</style>",
    unsafe_allow_html=True,
)
st.title("🔎 AML Transaction Monitoring Scenario Tuner")
st.caption("BMO/PNC-style · 4 typologies (structuring · rapid_movement · fan_in · fan_out) · synthetic data")

OUT  = ROOT / "outputs"
DATA = ROOT / "data"

if not (OUT / "meta.json").exists():
    st.warning("Run `python scripts/run_mvp.py` first to generate outputs.")
    st.stop()

meta = json.loads((OUT / "meta.json").read_text(encoding="utf-8"))

# ── KPI strip ─────────────────────────────────────────────────────
st.subheader("Key Metrics — LightGBM (Best Model)")
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("ROC-AUC",        f"{meta.get('lgbm_auc_roc', 0):.3f}")
c2.metric("Avg Precision",  f"{meta.get('lgbm_avg_precision', 0):.3f}")
c3.metric("Prec@5% Budget", f"{meta.get('lgbm_prec_at_budget', 0):.1%}")
c4.metric("Recall",         f"{meta.get('lgbm_recall', 0):.1%}")
c5.metric("FPR",            f"{meta.get('lgbm_fpr', 0):.1%}")
c6.metric("Alerts / TP",    f"{meta.get('lgbm_alerts_per_tp', 0):.1f}")

st.divider()

tabs = st.tabs([
    "Model Comparison",
    "Typology Coverage",
    "Score Distributions",
    "Alerts / TP",
    "Feature Importance",
    "Precision-Recall",
    "Raw Metrics",
    "Research Memo",
])

# ── Tab 0: Model Comparison ────────────────────────────────────────
with tabs[0]:
    img = OUT / "metrics_comparison.png"
    if img.exists():
        st.image(str(img), use_container_width=True)
    else:
        st.info("metrics_comparison.png not found — run run_mvp.py.")

# ── Tab 1: Typology Coverage ───────────────────────────────────────
with tabs[1]:
    img = OUT / "typology_coverage.png"
    if img.exists():
        st.image(str(img), use_container_width=True)
    # Interactive bar chart
    if (OUT / "metrics_summary.csv").exists():
        df = pd.read_csv(OUT / "metrics_summary.csv")
        typ_cols = [c for c in df.columns if c.startswith("coverage_")]
        if typ_cols:
            df_melt = df[["model"] + typ_cols].melt(
                id_vars="model", var_name="typology", value_name="coverage"
            )
            df_melt["typology"] = df_melt["typology"].str.replace("coverage_", "")
            fig = px.bar(
                df_melt, x="typology", y="coverage", color="model",
                barmode="group", title="Typology Coverage by Model",
                range_y=[0, 1],
            )
            apply_plotly_theme(fig)
            st.plotly_chart(fig, use_container_width=True)

# ── Tab 2: Score Distributions ─────────────────────────────────────
with tabs[2]:
    img = OUT / "score_distributions.png"
    if img.exists():
        st.image(str(img), use_container_width=True)

# ── Tab 3: Alerts / TP ────────────────────────────────────────────
with tabs[3]:
    img = OUT / "alerts_per_tp.png"
    if img.exists():
        st.image(str(img), use_container_width=True)
    if (OUT / "metrics_summary.csv").exists():
        df = pd.read_csv(OUT / "metrics_summary.csv")
        if "alerts_per_tp" in df.columns:
            fig = px.bar(
                df, x="model", y="alerts_per_tp",
                title="Alerts per True Positive (lower = better)",
                labels={"alerts_per_tp": "Alerts / TP"},
                color="model",
            )
            apply_plotly_theme(fig)
            st.plotly_chart(fig, use_container_width=True)

# ── Tab 4: Feature Importance ──────────────────────────────────────
with tabs[4]:
    img = OUT / "feature_importance.png"
    if img.exists():
        st.image(str(img), use_container_width=True)

# ── Tab 5: Precision-Recall ────────────────────────────────────────
with tabs[5]:
    img = OUT / "precision_recall_curves.png"
    if img.exists():
        st.image(str(img), use_container_width=True)

# ── Tab 6: Raw Metrics ─────────────────────────────────────────────
with tabs[6]:
    csv = OUT / "metrics_summary.csv"
    if csv.exists():
        df = pd.read_csv(csv)
        fmt: dict = {
            "recall": "{:.1%}", "fpr": "{:.1%}", "precision": "{:.1%}",
            "prec_at_budget": "{:.1%}", "alerts_per_tp": "{:.2f}",
        }
        fmt = {k: v for k, v in fmt.items() if k in df.columns}
        st.dataframe(df.style.format(fmt), use_container_width=True)
    else:
        st.info("metrics_summary.csv not found.")

    st.subheader("Typology Coverage by Tier")
    for tier, key in [
        ("Rules (Baseline)", "rules"),
        ("IsolationForest",  "if"),
        ("LightGBM",         "lgbm"),
    ]:
        tc = meta.get(f"typology_coverage_{key}", {})
        if tc:
            row_str = " | ".join(
                f"{k}: {f'{v:.0%}' if v is not None else '—'}"
                for k, v in tc.items()
            )
            st.write(f"**{tier}:** {row_str}")

# ── Tab 7: Research Memo ───────────────────────────────────────────
with tabs[7]:
    memo = OUT / "RESEARCH_MEMO.md"
    if memo.exists():
        st.markdown(memo.read_text(encoding="utf-8"))
    else:
        st.info("RESEARCH_MEMO.md not found — run run_mvp.py.")
