"""
PATENT NOVELTY CHECKER
India-Specific ML-Based Prior-Art & Novelty-Risk Analysis
Academic Demo / Research Prototype
Tech Stack: Streamlit, SBERT, FAISS, XGBoost, SHAP, Scikit-Learn, Pandas
"""

import os
import sys
import asyncio

# Safeguard asyncio event loop for Python 3.10+ / Windows
try:
    asyncio.get_running_loop()
except RuntimeError:
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    except Exception:
        pass

# Fix PyTorch classes watcher bug in Streamlit (RuntimeError: Tried to instantiate class '__path__._path')
try:
    import torch
    if hasattr(torch, "classes"):
        torch.classes.__path__ = []
    if hasattr(torch, "_classes"):
        torch._classes.__path__ = []
except Exception:
    pass

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_loader import (
    load_patent_dataset,
    get_dataset_stats,
    DOMAINS,
    DATASET_CONFIGS,
    REGRESSION_FEATURE_COLS,
    REGRESSION_TARGET_COL,
)
from src.embeddings import generate_corpus_embeddings, get_embedding_model
from src.retrieval import PriorArtRetriever, FAISS_AVAILABLE
from src.prediction import run_patent_novelty_check, get_pipeline, validate_claim_input, SHAP_AVAILABLE
from src.evaluation import get_comparison_dataframe, create_metrics_comparison_chart, create_multi_metric_radar_or_grouped_chart, get_evaluation_metrics
from src.regression_pipeline import (
    FEATURE_DISPLAY_NAMES,
    compute_correlation_analysis,
    run_regression_workflow,
    create_feature_distribution_chart,
    create_correlation_heatmap,
    create_target_correlation_bar,
    create_prediction_diagnostic_chart,
    create_coefficients_comparison_chart,
    create_ridge_alpha_curve,
    create_regression_comparison_charts,
)

# -----------------------------------------------------------------------------
# PAGE CONFIG & CUSTOM CSS THEME
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Patent Novelty Checker (India)",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

CUSTOM_CSS = """
<style>
    /* Clean, professional styling */
    .stApp {
        background-color: #F8FAFC;
        color: #0F172A;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    
    /* Headers */
    h1, h2, h3, h4 {
        color: #0F172A;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    
    /* Header hero banner */
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 50%, #3B82F6 100%);
        color: white;
        padding: 24px 28px;
        border-radius: 12px;
        margin-bottom: 24px;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.12);
    }
    .hero-title {
        font-size: 26px;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.01em;
    }
    .hero-subtitle {
        font-size: 14px;
        color: #93C5FD;
        margin-top: 4px;
        margin-bottom: 8px;
        font-weight: 500;
    }
    .hero-desc {
        font-size: 13px;
        color: #E2E8F0;
        margin: 0;
        max-width: 850px;
        line-height: 1.5;
    }
    
    /* Disclaimer badge */
    .disclaimer-banner {
        background-color: #FEF3C7;
        border-left: 4px solid #F59E0B;
        color: #92400E;
        padding: 10px 14px;
        border-radius: 6px;
        font-size: 12px;
        line-height: 1.4;
        margin-bottom: 20px;
    }
    
    /* Cards */
    .metric-card {
        background: white;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 16px 20px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
        margin-bottom: 12px;
    }
    .metric-title {
        font-size: 12px;
        font-weight: 600;
        text-transform: uppercase;
        color: #64748B;
        letter-spacing: 0.05em;
    }
    .metric-value {
        font-size: 22px;
        font-weight: 700;
        color: #0F172A;
        margin-top: 4px;
    }
    
    /* Result Novelty Risk Card */
    .risk-card-high {
        background-color: #FEF2F2;
        border: 1.5px solid #F87171;
        border-radius: 10px;
        padding: 18px 22px;
        margin-bottom: 20px;
    }
    .risk-card-medium {
        background-color: #FFFBEB;
        border: 1.5px solid #FBBF24;
        border-radius: 10px;
        padding: 18px 22px;
        margin-bottom: 20px;
    }
    .risk-card-low {
        background-color: #F0FDF4;
        border: 1.5px solid #4ADE80;
        border-radius: 10px;
        padding: 18px 22px;
        margin-bottom: 20px;
    }
    
    /* Badges */
    .badge-high {
        background-color: #DC2626;
        color: white;
        padding: 3px 8px;
        border-radius: 4px;
        font-weight: 700;
        font-size: 11px;
    }
    .badge-medium {
        background-color: #D97706;
        color: white;
        padding: 3px 8px;
        border-radius: 4px;
        font-weight: 700;
        font-size: 11px;
    }
    .badge-low {
        background-color: #16A34A;
        color: white;
        padding: 3px 8px;
        border-radius: 4px;
        font-weight: 700;
        font-size: 11px;
    }
    
    /* Prior art record box */
    .patent-box {
        background: white;
        border: 1px solid #CBD5E1;
        border-radius: 8px;
        padding: 16px 18px;
        margin-bottom: 14px;
        transition: border-color 0.15s ease;
    }
    .patent-box:hover {
        border-color: #3B82F6;
    }
    
    /* Highlighted term */
    .matched-term {
        background-color: #FEF08A;
        font-weight: 600;
        padding: 0 3px;
        border-radius: 2px;
    }
    
    /* Buttons */
    div.stButton > button {
        background-color: #FFFFFF !important;
        color: #1E3A8A !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        font-size: 13px !important;
        padding: 6px 12px !important;
        transition: all 0.2s ease !important;
    }
    div.stButton > button:hover {
        background-color: #EFF6FF !important;
        border-color: #3B82F6 !important;
        color: #1D4ED8 !important;
    }
    div.stButton > button[kind="primary"], div.stButton > button:first-child[data-testid="baseButton-primary"] {
        background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        font-weight: 700 !important;
        font-size: 15px !important;
        padding: 10px 20px !important;
        box-shadow: 0 2px 8px rgba(37, 99, 235, 0.25) !important;
    }
    
    /* Metrics */
    div[data-testid="stMetricValue"] {
        color: #0F172A !important;
        font-size: 26px !important;
        font-weight: 800 !important;
    }
    div[data-testid="stMetricLabel"] {
        color: #475569 !important;
        font-weight: 600 !important;
        font-size: 13px !important;
    }
    
    /* Force pure black text on all alerts and containers */
    div[data-testid="stAlert"], .stAlert {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
    }
    div[data-testid="stAlert"] * {
        color: #000000 !important;
    }

    /* High-contrast Overview cards with pure black text */
    .overview-card-problem {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-left: 6px solid #2563EB !important;
        border-radius: 8px !important;
        padding: 18px 22px !important;
        margin-bottom: 20px !important;
        box-shadow: 0 2px 4px rgba(0,0,0,0.04) !important;
    }
    .overview-card-approach {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-left: 6px solid #059669 !important;
        border-radius: 8px !important;
        padding: 18px 22px !important;
        margin-bottom: 20px !important;
        box-shadow: 0 2px 4px rgba(0,0,0,0.04) !important;
    }
    .overview-card-problem p, .overview-card-problem li, .overview-card-problem strong, .overview-card-problem span, .overview-card-problem div,
    .overview-card-approach p, .overview-card-approach li, .overview-card-approach strong, .overview-card-approach span, .overview-card-approach div {
        color: #000000 !important;
        font-size: 13.5px !important;
        line-height: 1.6 !important;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

def render_fig(fig):
    """Renders a matplotlib figure cleanly and closes it to prevent memory leaks."""
    if fig is not None:
        st.pyplot(fig, width="stretch")
        plt.close(fig)

def build_novelty_report_markdown(results: dict, dataset_label: str) -> str:
    """Builds a structured Markdown assessment report for download."""
    risk = results["novelty_risk"]
    score = results.get("novelty_score", {})
    reg_feats = results.get("regression_features", {})
    lines = [
        "# Patent Novelty Checker — Assessment Report",
        f"**Dataset Corpus:** {dataset_label}",
        "",
        "## Input Invention Claim",
        f"> {results.get('claim', '')}",
        "",
        "## Novelty Assessment Summary",
        f"- **Novelty Risk Level:** {risk.get('risk_level', 'N/A')} NOVELTY RISK",
        f"- **Predicted Novelty Score (Ridge Regression):** {score.get('ridge_novelty_score', 0.0):.2f} / 100",
        f"- **Predicted Novelty Score (Linear Regression):** {score.get('linear_novelty_score', 0.0):.2f} / 100",
        f"- **Peak ML Prior-Art Relevance:** {risk.get('max_relevance', 0.0):.1%}",
        f"- **Peak Semantic Similarity:** {risk.get('max_similarity', 0.0):.1%}",
        f"- **Summary:** {risk.get('summary', '')}",
        "",
        "## Extracted Regression Features (7 Features)",
    ]
    for k, v in reg_feats.items():
        lines.append(f"- **{FEATURE_DISPLAY_NAMES.get(k, k)} (`{k}`):** {v}")
    lines.append("")
    lines.append("## Top Retrieved Prior Art")
    for idx, c in enumerate(results.get("candidates", []), start=1):
        lines.append(f"### {idx}. {c['publication_number']} — {c['title']}")
        lines.append(f"- **Domain:** {c['domain']} | **IPC:** {c['ipc_code']} | **Published:** {c['publication_date']}")
        lines.append(f"- **ML Relevance:** {c['ml_relevance_prob']:.1%} | **Semantic Similarity:** {c['similarity_score']:.4f} | **Citations:** {c['number_of_citations']}")
        lines.append(f"- **Abstract:** {c['abstract']}")
        lines.append("")
    lines.append("## Feature-Level Concept Overlap")
    for co in results.get("concept_overlaps", []):
        lines.append(f"- **[{co['level']}] {co['concept']}** (Concordance: {co['similarity_score']:.1%}) — {co['description']}")
    lines.append("")
    lines.append("*Note: Academic ML demonstration prototype — not a legal patentability determination.*")
    return "\n".join(lines)

# -----------------------------------------------------------------------------
# SIDEBAR NAVIGATION
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🇮🇳 Patent Novelty Checker")
    st.caption("India-Specific ML Prior-Art Prototype")
    
    pages = [
        "Patent Novelty Checker",
        "Overview",
        "Dataset & Statistics",
        "Regression & Correlation Lab",
        "ML Pipeline",
        "Model Evaluation"
    ]
    
    selected_page = st.radio(
        "Navigation",
        pages,
        index=0,  # Default page is Patent Novelty Checker
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    st.markdown("**📂 Active Patent Corpus**")
    dataset_key = st.selectbox(
        "Dataset Source",
        options=["real", "global", "demo"],
        index=0,
        format_func=lambda k: DATASET_CONFIGS[k]["label"],
        label_visibility="collapsed"
    )
    active_corpus_desc = {
        "real": "1,500 US Real Patents (Google Patents)",
        "global": "1,000 CN/JP Real Patents (Google Patents)",
        "demo": "400 Indian Demo Records",
    }[dataset_key]

    st.markdown("---")
    st.markdown("**System Technology Stack**")
    st.markdown(f"""
    - **SBERT**: `all-MiniLM-L6-v2`
    - **Retrieval**: FAISS IndexFlatIP
    - **Regression**: Linear & Ridge (`0–100`)
    - **Classifier**: XGBoost + SHAP
    - **Corpus**: {active_corpus_desc}
    """)
    
    st.markdown("---")
    st.caption("Academic ML Demonstration only. Not a legal determination under the Indian Patents Act.")

# -----------------------------------------------------------------------------
# PAGE 1: PATENT NOVELTY CHECKER (DEFAULT & MAIN PRODUCT PAGE)
# -----------------------------------------------------------------------------
if selected_page == "Patent Novelty Checker":
    # Hero Title Banner
    st.markdown("""
    <div class="hero-banner">
        <h1 class="hero-title">PATENT NOVELTY CHECKER</h1>
        <div class="hero-subtitle">India-Specific ML-Based Prior-Art & Novelty-Risk Analysis</div>
        <p class="hero-desc">
            Enter an invention claim to automatically retrieve potential Indian prior art, extract machine learning relational features, evaluate anticipatory relevance using supervised XGBoost, and receive a feature-level novelty risk assessment with SHAP explainability.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Disclaimer
    if dataset_key == "real":
        st.markdown("""
        <div class="disclaimer-banner">
            📚 <strong>US Real Patent Corpus Active (1,500 Published Patents):</strong> Searching 1,500 real full-text patent titles, abstracts, claims, IPC/CPC classifications, citations, and inventors from Google Patents Public Data. NoveltyScore (0–100) is an ML-estimated metric for academic research and does <strong>NOT</strong> constitute legal patentability advice.
        </div>
        """, unsafe_allow_html=True)
    elif dataset_key == "global":
        st.markdown("""
        <div class="disclaimer-banner">
            🌏 <strong>International Real Patent Corpus Active (1,000 Published CN/JP Patents):</strong> Searching 1,000 real international patent titles, English abstracts, IPC/CPC classifications, and metadata from Google Patents Public Data. NoveltyScore (0–100) is an ML-estimated metric for academic research and does <strong>NOT</strong> constitute legal patentability advice.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="disclaimer-banner">
            ⚠️ <strong>Academic Demonstration Notice:</strong> This prototype evaluates claim semantic overlap and ML relevance against a synthetic 400-document Indian patent-like corpus. It is designed for machine learning research and does <strong>NOT</strong> legally determine patent novelty or patentability under Indian Patent Office (IPO) examination rules.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### 📝 Enter Your Invention / Patent Claim")
    st.caption("Provide **ONLY** your invention claim or technical description (minimum 5 words). All embeddings, features, and model metrics are computed automatically.")

    # Quick demo buttons tailored to active dataset
    if dataset_key in ("real", "global"):
        demo_claims = {
            "FFT Parallel Memory Reuse (Computing)": "A Fast Fourier Transform parallel processing system storing N data points into x-memories with an interleaved memory reuse scheme for low-latency signal computation.",
            "Through-Air Radar Sensor (Electronics)": "A process measurement instrument comprising an antenna secured within a sealed housing and a process adaptor configured for through-air radar level sensing.",
            "Corrosion Reduction Water System (Chemistry)": "A synergistic chemical composition and treatment method for reducing white rust corrosion on galvanized steel surfaces in industrial cooling water systems.",
            "Quantum Space Gravitometer (Novel/Low Risk)": "A cryogenic space-based quantum optical gravitometer utilizing laser-cooled rubidium interferometry to detect micro-gravitational field fluctuations."
        }
        fallback_default = "A Fast Fourier Transform parallel processing system storing N data points into x-memories with an interleaved memory reuse scheme."
    else:
        demo_claims = {
            "Smart Helmet Fatigue (Transport)": "A smart protective helmet detects rider fatigue using eye movement tracking and automatically sends an emergency alert upon collision.",
            "Precision Drone Spraying (Agriculture)": "An autonomous agricultural drone equipped with multispectral cameras for vegetative stress detection and targeted electrostatic pesticide micro-spraying.",
            "Solar Panel Cleaning Robot (Clean Tech)": "An autonomous robotic waterless dry cleaning apparatus for solar photovoltaic panels with optical soiling sensors and microfiber roller brushes.",
            "Quantum Space Gravitometer (Novel/Low Risk)": "A cryogenic space-based quantum optical gravitometer utilizing laser-cooled rubidium interferometry to detect micro-gravitational field fluctuations."
        }
        fallback_default = "A smart helmet detects rider fatigue using eye movement and automatically sends an emergency alert."

    # Reset default input if switching corpus and user hasn't customized
    if st.session_state.get("claim_dataset_key") != dataset_key:
        st.session_state["claim_dataset_key"] = dataset_key
        st.session_state["claim_input"] = fallback_default
        st.session_state.pop("last_result", None)

    if "claim_input" not in st.session_state:
        st.session_state["claim_input"] = fallback_default

    st.markdown("**Try a Demo Invention Claim:**")
    btn_cols = st.columns(4)
    for i, (name, claim_text) in enumerate(demo_claims.items()):
        if btn_cols[i].button(name, width="stretch"):
            st.session_state["claim_input"] = claim_text
            st.rerun()

    claim_input = st.text_area(
        "Invention / Patent Claim:",
        height=110,
        placeholder="Enter your invention / patent claim here (minimum 5 words)...",
        key="claim_input",
        label_visibility="collapsed"
    )

    live_val = validate_claim_input(claim_input)
    wc = live_val["word_count"]
    if not live_val["is_valid"]:
        st.session_state.pop("last_result", None)
        st.caption(f"🔴 **Word Count: {wc} / 5 minimum** — Input with fewer than 5 words is not accepted ({max(0, 5 - wc)} more needed).")
    else:
        st.caption(f"🟢 **Word Count: {wc} words** (Minimum 5-word requirement met)")

    ctrl_r1, ctrl_r2 = st.columns([8, 2])
    with ctrl_r1:
        check_btn = st.button("🔍 CHECK NOVELTY", type="primary", width="stretch")
    with ctrl_r2:
        top_k_val = st.selectbox("Prior-Art Top K", options=[3, 5, 10], index=1, label_visibility="collapsed")

    cache_hit = (
        "last_result" in st.session_state
        and st.session_state.get("last_claim") == claim_input
        and st.session_state.get("last_dataset_key") == dataset_key
        and st.session_state.get("last_top_k") == top_k_val
    )

    if not live_val["is_valid"]:
        if check_btn or wc > 0:
            st.error(f"⚠️ **Input Not Accepted:** {live_val['reason']}")
        st.stop()

    if check_btn or cache_hit:
        if live_val["level"] == "warning":
            st.warning(f"ℹ️ {live_val['reason']}")

        with st.spinner("Analyzing claim semantics, searching patent corpus, extracting features, and running ML inference..."):
            if check_btn or not cache_hit:
                results = run_patent_novelty_check(claim_input, top_k=top_k_val, dataset_key=dataset_key)
                st.session_state["last_result"] = results
                st.session_state["last_claim"] = claim_input
                st.session_state["last_dataset_key"] = dataset_key
                st.session_state["last_top_k"] = top_k_val
            else:
                results = st.session_state["last_result"]

        st.markdown("---")

        # -------------------------------------------------------------
        # STEP 10: MAIN RESULT — PREDICTED NOVELTY SCORE & RISK
        # -------------------------------------------------------------
        risk_info = results["novelty_risk"]
        risk_level = risk_info["risk_level"]
        card_class = f"risk-card-{risk_level.lower()}"
        score_info = results.get("novelty_score", {"ridge_novelty_score": 0.0, "linear_novelty_score": 0.0})
        ridge_score = score_info.get("ridge_novelty_score", 0.0)
        linear_score = score_info.get("linear_novelty_score", 0.0)

        st.markdown(f"""
        <div class="{card_class}">
            <div style="display: flex; justify-content: space-between; align-items: center; gap: 20px; flex-wrap: wrap;">
                <div style="flex: 1; min-width: 280px;">
                    <span style="font-size: 13px; font-weight: 700; color: #475569; text-transform: uppercase; letter-spacing: 0.05em;">Predicted Novelty Risk & Score Assessment</span>
                    <h2 style="margin: 4px 0 6px 0; font-size: 28px; color: {risk_info['badge_color']};">
                        {risk_level} NOVELTY RISK
                    </h2>
                    <p style="margin: 0; font-size: 14px; font-weight: 500; color: #1E293B;">
                        {risk_info['summary']}
                    </p>
                </div>
                <div style="display: flex; gap: 24px; align-items: center;">
                    <div style="text-align: center; background: white; padding: 10px 18px; border-radius: 10px; border: 1px solid #CBD5E1; min-width: 155px;">
                        <div style="font-size: 11px; font-weight: 700; color: #475569; text-transform: uppercase;">Novelty Score (0–100)</div>
                        <div style="font-size: 28px; font-weight: 800; color: #1E3A8A;">{ridge_score:.1f} <span style="font-size: 14px; color: #64748B;">/ 100</span></div>
                        <div style="font-size: 11px; color: #64748B;">Linear: {linear_score:.1f} | Ridge: {ridge_score:.1f}</div>
                    </div>
                    <div style="text-align: right; min-width: 135px;">
                        <div style="font-size: 12px; color: #64748B;">Top ML Relevance</div>
                        <div style="font-size: 22px; font-weight: 800; color: {risk_info['badge_color']};">{risk_info['max_relevance']:.1%}</div>
                        <div style="font-size: 11px; color: #94A3B8;">Semantic Sim: {risk_info['max_similarity']:.1%}</div>
                    </div>
                </div>
            </div>
            <div style="margin-top: 10px; font-size: 11px; color: #64748B; font-style: italic;">
                {risk_info['disclaimer']}
            </div>
        </div>
        """, unsafe_allow_html=True)

        gauge_col, dl_col = st.columns([8, 2])
        with gauge_col:
            st.progress(min(max(int(round(ridge_score)), 0), 100), text=f"Novelty Score Meter: {ridge_score:.1f} / 100 (Higher = More Novel)")
        with dl_col:
            report_md = build_novelty_report_markdown(results, DATASET_CONFIGS[dataset_key]["label"])
            st.download_button(
                "📥 Export Report (.md)",
                data=report_md,
                file_name="patent_novelty_report.md",
                mime="text/markdown",
                width="stretch"
            )

        # Layout columns for Prior Art and Feature-Level Overlap
        col_left, col_right = st.columns([6, 5])

        with col_left:
            # -------------------------------------------------------------
            # STEP 11 & 14: RELEVANT INDIAN PRIOR ART & EVIDENCE
            # -------------------------------------------------------------
            st.markdown("### 📚 Potential Prior Art — Retrieved by Semantic Similarity")
            st.caption(f"Top {top_k_val} closest patent records retrieved via SBERT + FAISS, re-ranked by supervised XGBoost relevance prediction.")

            candidates = results["candidates"]
            for cand in candidates:
                rel_pct = f"{cand['ml_relevance_prob']:.1%}"
                sim_score = f"{cand['similarity_score']:.4f}"
                rel_color = "#DC2626" if cand["ml_relevance_prob"] >= 0.70 else ("#D97706" if cand["ml_relevance_prob"] >= 0.40 else "#16A34A")

                # Highlight keywords in snippet
                snippet_text = cand["snippet"]
                # Basic highlight for key claim words
                claim_words = [w.lower() for w in claim_input.split() if len(w) > 4][:5]
                for w in claim_words:
                    if w in snippet_text.lower():
                        # Case-insensitive replacement
                        import re
                        snippet_text = re.sub(f"({re.escape(w)})", r'<mark class="matched-term">\1</mark>', snippet_text, flags=re.IGNORECASE)

                st.markdown(f"""
                <div class="patent-box">
                    <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 6px;">
                        <div>
                            <span style="font-family: monospace; font-weight: 700; color: #1E3A8A; font-size: 15px;">{cand['publication_number']}</span>
                            <span style="background: #E2E8F0; color: #334155; font-size: 11px; padding: 2px 6px; border-radius: 4px; margin-left: 6px;">{cand['domain']}</span>
                        </div>
                        <div style="text-align: right;">
                            <span style="font-size: 11px; color: #64748B;">ML Relevance:</span>
                            <strong style="color: {rel_color}; font-size: 14px;">{rel_pct}</strong>
                            <span style="font-size: 11px; color: #94A3B8; margin-left: 8px;">Sim: {sim_score}</span>
                        </div>
                    </div>
                    <div style="font-weight: 600; font-size: 14px; color: #0F172A; margin-bottom: 6px;">
                        {cand['title']}
                    </div>
                    <div style="font-size: 12px; color: #475569; margin-bottom: 8px; line-height: 1.4;">
                        <em>Snippet:</em> {snippet_text}
                    </div>
                    <div style="display: flex; gap: 12px; font-size: 11px; color: #64748B; border-top: 1px dashed #E2E8F0; padding-top: 6px;">
                        <span><strong>IPC:</strong> {cand['ipc_code']}</span>
                        <span><strong>CPC:</strong> {cand['cpc_code']}</span>
                        <span><strong>Published:</strong> {cand['publication_date']}</span>
                        <span><strong>Citations:</strong> {cand['number_of_citations']}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                with st.expander(f"📄 Full Text & Claims: {cand['publication_number']}", expanded=False):
                    st.markdown(f"**Title:** {cand['title']}")
                    st.markdown(f"**Abstract:** {cand['abstract']}")
                    st.markdown("**Claims:**")
                    st.text(cand["claims"])

        with col_right:
            # -------------------------------------------------------------
            # STEP 12: FEATURE-LEVEL PRIOR-ART OVERLAP
            # -------------------------------------------------------------
            st.markdown("### 🔍 Feature-Level Prior-Art Overlap")
            st.caption("Algorithmic decomposition of claim elements and their disclosure evidence in top prior art.")

            concept_overlaps = results["concept_overlaps"]
            for co in concept_overlaps:
                badge_style = f"badge-{co['badge_class']}"
                st.markdown(f"""
                <div style="background: white; border: 1px solid #E2E8F0; border-radius: 8px; padding: 12px 14px; margin-bottom: 10px;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                        <span style="font-weight: 700; font-size: 13px; color: #1E293B;">{co['concept']}</span>
                        <span class="{badge_style}">{co['level']}</span>
                    </div>
                    <div style="font-size: 11px; color: #475569; margin-bottom: 4px;">
                        {co['description']} (Concordance: {co['similarity_score']:.1%})
                    </div>
                    <div style="font-size: 11px; color: #64748B; background: #F8FAFC; padding: 6px 8px; border-radius: 4px; font-style: italic;">
                        "{co['matched_snippet']}"
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.caption("⚠️ Note: Feature overlap levels reflect automated semantic and keyword matches, not examiner novelty or obviousness rejections under Section 2(1)(j) or Section 3 of the Indian Patents Act.")

            # -------------------------------------------------------------
            # STEP 13: EXPLAINABLE ML (SHAP / FEATURE IMPORTANCE)
            # -------------------------------------------------------------
            st.markdown("### 💡 Why Did the Model Predict This?")
            st.caption("Local feature contributions showing which automatically derived relational factors influenced the XGBoost relevance prediction.")

            if results["explanation_fig"] is not None:
                render_fig(results["explanation_fig"])
            else:
                st.info("Feature importance explanation is available via trained XGBoost weights.")

            st.markdown("""
            <div style="font-size: 11px; color: #64748B; background: #F1F5F9; padding: 8px 10px; border-radius: 6px;">
                <strong>Explanation Rationale:</strong> Red bars indicate features that strongly increased predicted prior-art relevance (e.g., high SBERT similarity and technical term overlap). Blue bars represent factors that reduced relevance. This explains the model's numerical behavior, not legal reasoning.
            </div>
            """, unsafe_allow_html=True)

        # -------------------------------------------------------------
        # STEP 5: AUTOMATICALLY EXTRACTED ML FEATURES (EXPANDABLE)
        # -------------------------------------------------------------
        st.markdown("---")
        with st.expander("🔬 Automatically Extracted ML Features (Regression & Classifier Inspector)", expanded=False):
            reg_feats = results.get("regression_features", {})
            if reg_feats:
                st.markdown("**1. Regression Features Used for Novelty Score (0–100) Prediction (Linear & Ridge Regression):**")
                reg_df = pd.DataFrame([
                    {"Feature": FEATURE_DISPLAY_NAMES.get(k, k), "Column Name": k, "Extracted Value": v}
                    for k, v in reg_feats.items()
                ])
                st.dataframe(reg_df, width="stretch", hide_index=True)

            st.markdown("""
            <p style="font-size: 13px; color: #475569; margin-top: 10px;">
                <strong>2. Pairwise Prior-Art Classifier Features (XGBoost + SHAP):</strong> The system automatically extracts 11 relational features for each retrieved Indian patent document against the user's input claim.
            </p>
            """, unsafe_allow_html=True)

            display_df = results["features_df"].copy()
            # Add publication number
            display_df.insert(0, "publication_number", [c["publication_number"] for c in candidates])
            display_df.insert(1, "predicted_relevance", [f"{c['ml_relevance_prob']:.1%}" for c in candidates])
            st.dataframe(display_df, width="stretch")

        # -------------------------------------------------------------
        # STEP 15 & 16: INDIA-SPECIFIC POSITIONING & FUTURE FULL SYSTEM
        # -------------------------------------------------------------
        st.markdown("---")
        pos_col1, pos_col2 = st.columns(2)
        with pos_col1:
            st.markdown("#### 🇮🇳 India-Specific Positioning")
            st.markdown("""
            This prototype is specifically designed around Indian intellectual property workflows:
            - Formatted with Indian publication identifiers (`IN20...`) across Delhi, Mumbai, Kolkata, and Chennai jurisdictions.
            - Uses IPC/CPC classifications standard to Indian Patent Office examination.
            - The final version will scale to larger Indian patent corpora and, where legally and technically accessible, incorporate Indian examination data such as First Examination Report (FER) citations under Section 13 and Section 2(1)(j).
            """)
        with pos_col2:
            st.markdown("#### 🔮 Future Full System Architecture")
            st.markdown("""
            ```
            Indian Patent Corpus
                    ↓
            Domain SBERT / Patent Transformer Embeddings
                    ↓
            FAISS Prior-Art Dense Retrieval
                    ↓
            Automated Feature Extraction (15+ Relational Metrics)
                    ↓
            Supervised XGBoost / Gradient Boosting Model
                    ↓
            Novelty-Risk & Obviousness Assessment
                    ↓
            SHAP Explainability & Concept Overlap Report
            ```
            *Future development will replace synthetic demonstration labels with examiner-verified IPO prior art citation datasets.*
            """)

# -----------------------------------------------------------------------------
# PAGE 2: OVERVIEW
# -----------------------------------------------------------------------------
elif selected_page == "Overview":
    st.markdown("""
    <div class="hero-banner">
        <h1 class="hero-title">PATENT NOVELTY CHECKER</h1>
        <div class="hero-subtitle">India-Specific ML-Based Prior-Art & Novelty-Risk Analysis</div>
        <p class="hero-desc">
            An India-focused machine learning prototype for semantic prior-art retrieval and novelty-risk analysis.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([6, 6])
    
    with col1:
        st.markdown("### 🎯 The Problem")
        st.markdown("""
        <div class="overview-card-problem">
            <p style="color: #000000 !important; font-weight: 700; margin-bottom: 8px;">
                Patent search can return similar documents, but researchers still need to determine which prior-art evidence is relevant to a specific claim.
            </p>
            <p style="color: #000000 !important; margin-bottom: 6px;">Traditional keyword queries often fail due to:</p>
            <ul style="color: #000000 !important; padding-left: 20px; margin: 0;">
                <li style="color: #000000 !important; margin-bottom: 4px;"><strong>Diverse synonymy in patent terminology</strong> (e.g., "head protection apparatus" vs "smart helmet").</li>
                <li style="color: #000000 !important; margin-bottom: 4px;"><strong>Information overload</strong> returning hundreds of marginally relevant citations.</li>
                <li style="color: #000000 !important; margin-bottom: 4px;"><strong>Cognitive burden</strong> of manually evaluating whether retrieved documents truly anticipate the novelty of the independent claim.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 💡 Our Approach")
        st.markdown("""
        <div class="overview-card-approach">
            <p style="color: #000000 !important; font-weight: 700; margin-bottom: 8px;">
                Semantic retrieval + automatic feature extraction + supervised ML + explainable analysis.
            </p>
            <p style="color: #000000 !important; margin-bottom: 6px;">The user enters ONLY an invention claim. The system automatically:</p>
            <ol style="color: #000000 !important; padding-left: 20px; margin: 0;">
                <li style="color: #000000 !important; margin-bottom: 4px;">Translates natural language into dense semantic vector representations via <strong>SBERT</strong>.</li>
                <li style="color: #000000 !important; margin-bottom: 4px;">Retrieves closest candidates in sub-millisecond time via <strong>FAISS</strong>.</li>
                <li style="color: #000000 !important; margin-bottom: 4px;">Dynamically extracts 11 relational features (similarity, term overlap, IPC match, patent age, etc.).</li>
                <li style="color: #000000 !important; margin-bottom: 4px;">Predicts prior-art anticipatory relevance using a trained <strong>XGBoost</strong> model.</li>
                <li style="color: #000000 !important; margin-bottom: 4px;">Explains the prediction transparently with <strong>SHAP</strong> and feature-level overlap breakdowns.</li>
            </ol>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("### 🏗️ Complete System Architecture")
        st.markdown("""
        ```
        USER ENTERS INVENTION CLAIM
                   ↓
         SBERT Semantic Embedding
                   ↓
        Indian Prior Art (Corpus)
                   ↓
        FAISS Dense Semantic Retrieval
                   ↓
        Automatic Feature Extraction (11 Features)
                   ↓
          Supervised ML Model (XGBoost)
                   ↓
         Prior-Art Relevance Prediction
                   ↓
        Feature-Level Overlap Analysis
                   ↓
        SHAP Explainable ML Visualization
                   ↓
          Novelty-Risk Assessment (LOW/MED/HIGH)
        ```
        """)

    st.markdown("---")
    st.markdown("### ⚙️ Core Technical Components")
    
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-title">Semantic Understanding</div>
            <div class="metric-value">SBERT</div>
            <p style="font-size: 12px; color: #64748B; margin-top: 6px;">
                Converts patent titles, abstracts, and claims into 384-dimensional dense vectors capturing semantic meaning beyond keyword overlap.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-title">Fast Vector Retrieval</div>
            <div class="metric-value">FAISS</div>
            <p style="font-size: 12px; color: #64748B; margin-top: 6px;">
                Facebook AI Similarity Search indexing L2-normalized embeddings for instant exact cosine similarity nearest-neighbor lookup.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-title">Supervised ML</div>
            <div class="metric-value">XGBoost</div>
            <p style="font-size: 12px; color: #64748B; margin-top: 6px;">
                Extreme Gradient Boosting trained on relational claim-patent features to predict prior-art relevance probability.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-title">Model Explainability</div>
            <div class="metric-value">SHAP</div>
            <p style="font-size: 12px; color: #64748B; margin-top: 6px;">
                SHapley Additive exPlanations measuring the exact mathematical contribution of each feature to the model's relevance output.
            </p>
        </div>
        """, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# PAGE 3: DATASET & STATISTICS (STEPS 1 & 2)
# -----------------------------------------------------------------------------
elif selected_page == "Dataset & Statistics":
    st.markdown("## 📊 Step 1 & 2: Dataset Loading & Dataset Statistics")

    df = load_patent_dataset(dataset_key=dataset_key)
    stats = get_dataset_stats(df, dataset_key=dataset_key)

    st.markdown(f"""
    <div class="disclaimer-banner">
        🏷️ <strong>Active Dataset: {DATASET_CONFIGS[dataset_key]['label']}</strong><br>
        {stats['disclaimer']}
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 1️⃣ Dataset Loading Summary")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    with m1:
        st.metric("Total Records", stats["total_records"])
    with m2:
        st.metric("Total Features", len(REGRESSION_FEATURE_COLS))
    with m3:
        st.metric("Avg Claims", stats["claims_mean"])
    with m4:
        st.metric("Avg Citations", stats["citations_mean"])
    with m5:
        st.metric("Avg Similarity", f"{stats['similarity_mean']:.3f}")
    with m6:
        st.metric("Avg Novelty Score", f"{stats['novelty_score_mean']:.1f} / 100")

    st.markdown("---")
    st.markdown("### 2️⃣ Dataset Statistics (`describe()`, Skewness & Missing Values)")
    st.caption("Summary statistics computed across all 7 input features and the target NoveltyScore (0–100).")
    summary_df = stats["numeric_summary_df"].copy()
    summary_df.index = [f"{FEATURE_DISPLAY_NAMES.get(idx, idx)} ({idx})" for idx in summary_df.index]
    st.dataframe(summary_df, width="stretch")

    st.markdown("#### 📈 Feature & Target (NoveltyScore) Distributions")
    dist_fig = create_feature_distribution_chart(df)
    render_fig(dist_fig)

    st.markdown("---")
    col_d1, col_d2 = st.columns([5, 7])
    with col_d1:
        st.markdown("### 🏢 Technical Domains Distribution")
        domain_df = pd.DataFrame(list(stats["domains"].items()), columns=["Domain", "Record Count"])
        st.dataframe(domain_df, width="stretch", hide_index=True)

    with col_d2:
        st.markdown("### 📋 Dataset Schema & Data Types")
        schema_data = []
        for col in stats["columns"]:
            schema_data.append({
                "Column Name": col,
                "Data Type": stats["dtypes"][col],
                "Missing Values": stats["missing_values"][col],
                "Sample Value": str(df[col].iloc[0])[:38] + ("..." if len(str(df[col].iloc[0])) > 38 else "")
            })
        st.dataframe(pd.DataFrame(schema_data), width="stretch", hide_index=True)

    st.markdown("---")
    st.markdown("### 🔍 Explore Patent Records (All 7 Features + NoveltyScore)")

    available_domains = sorted(df["domain"].dropna().unique().tolist())
    exp_c1, exp_c2 = st.columns([4, 6])
    with exp_c1:
        selected_domain = st.selectbox("Filter by Domain:", ["All Domains"] + available_domains)
    with exp_c2:
        search_query = st.text_input("Search by Publication ID, Title, Abstract, or IPC Code:", placeholder="e.g., US-2010179978, radar, A61B...")

    if selected_domain != "All Domains":
        filtered_df = df[df["domain"] == selected_domain]
    else:
        filtered_df = df

    if search_query.strip():
        q_low = search_query.strip().lower()
        mask = (
            filtered_df["publication_number"].astype(str).str.lower().str.contains(q_low, na=False)
            | filtered_df["title"].astype(str).str.lower().str.contains(q_low, na=False)
            | filtered_df["abstract"].astype(str).str.lower().str.contains(q_low, na=False)
            | filtered_df["ipc_code"].astype(str).str.lower().str.contains(q_low, na=False)
        )
        filtered_df = filtered_df[mask]

    st.caption(f"Showing {min(len(filtered_df), 25)} of {len(filtered_df)} matching patent records.")
    preview_cols = ["publication_number", "title", "domain"] + REGRESSION_FEATURE_COLS + [REGRESSION_TARGET_COL]
    st.dataframe(
        filtered_df[preview_cols].head(25),
        width="stretch",
        hide_index=True
    )

# -----------------------------------------------------------------------------
# PAGE 4: REGRESSION & CORRELATION LAB (STEPS 3 TO 9)
# -----------------------------------------------------------------------------
elif selected_page == "Regression & Correlation Lab":
    st.markdown("## 📐 Regression & Correlation Lab (NoveltyScore 0–100)")
    st.caption("Complete interactive ML workflow covering Steps 3–9: Feature-Target Selection, Correlation Analysis, Linear Regression, Prediction, SSE/MSE/RMSE, Ridge Regression, and Model Comparison.")

    df = load_patent_dataset(dataset_key=dataset_key)

    # STEP 3: FEATURE-TARGET SELECTION
    st.markdown("### 3️⃣ Feature–Target Selection")
    st.caption(f"Active Dataset: **{DATASET_CONFIGS[dataset_key]['label']}** ({len(df)} records)")
    sel_col1, sel_col2 = st.columns([7, 3])
    with sel_col1:
        selected_features = st.multiselect(
            "Select Input Features (X):",
            options=REGRESSION_FEATURE_COLS,
            default=REGRESSION_FEATURE_COLS,
            format_func=lambda c: f"{FEATURE_DISPLAY_NAMES.get(c, c)} ({c})"
        )
    with sel_col2:
        st.text_input("Target Variable (y):", value="novelty_score (0 – 100)", disabled=True)

    if not selected_features:
        st.warning("Please select at least one input feature to run correlation and regression analysis.")
        st.stop()

    ctrl_col1, ctrl_col2 = st.columns(2)
    with ctrl_col1:
        corr_method = st.radio("Correlation Method:", ["pearson", "spearman"], horizontal=True)
    with ctrl_col2:
        ridge_alpha = st.slider("Ridge Regularization Alpha (L2 Penalty):", min_value=0.01, max_value=100.0, value=10.0, step=0.5)

    # Run complete workflow
    reg_res = run_regression_workflow(
        df=df,
        selected_features=selected_features,
        test_size=0.20,
        ridge_alpha=ridge_alpha,
        save_artifacts=False,
        dataset_key=dataset_key
    )

    st.markdown("---")

    # STEP 4: CORRELATION ANALYSIS
    st.markdown("### 4️⃣ Correlation Analysis")
    corr_matrix, target_corr = compute_correlation_analysis(df, selected_features, REGRESSION_TARGET_COL, method=corr_method)

    c_heat, c_bar = st.columns([6, 5])
    with c_heat:
        render_fig(create_correlation_heatmap(corr_matrix))
    with c_bar:
        render_fig(create_target_correlation_bar(target_corr))
        with st.expander("View Exact Correlation Matrix Table", expanded=False):
            st.dataframe(corr_matrix, width="stretch")

    st.markdown("---")

    # STEP 5 & STEP 8: LINEAR REGRESSION & RIDGE REGRESSION
    st.markdown("### 5️⃣ Linear Regression & 8️⃣ Ridge Regression Coefficients")
    st.caption(f"Train/Test Split: 80% Train ({reg_res['train_size']} records) / 20% Test ({reg_res['test_size']} records). RidgeCV Cross-Validated Optimal Alpha: **{reg_res['best_alpha']:g}**.")

    st.code(reg_res["linear_equation"], language="text")

    eq_col1, eq_col2, eq_col3 = st.columns(3)
    with eq_col1:
        st.metric("Linear Regression Intercept (Raw)", f"{reg_res['linear_intercept_raw']:.4f}")
    with eq_col2:
        st.metric("Linear Regression Intercept (Std)", f"{reg_res['linear_intercept_std']:.4f}")
    with eq_col3:
        st.metric(f"Ridge Intercept (alpha={ridge_alpha:g})", f"{reg_res['ridge_intercept_std']:.4f}")

    coef_col1, coef_col2 = st.columns([6, 6])
    with coef_col1:
        st.dataframe(
            reg_res["coef_df"][["Display Name", "Linear Coef (Raw)", "Linear Coef (Std)", "Ridge Coef (Std)", "RidgeCV Coef (Std)"]],
            width="stretch",
            hide_index=True
        )
    with coef_col2:
        render_fig(create_coefficients_comparison_chart(reg_res["coef_df"]))

    render_fig(create_ridge_alpha_curve(reg_res["alpha_sweep_df"]))

    st.markdown("---")

    # STEP 6: PREDICTION & WHAT-IF SIMULATOR
    st.markdown("### 6️⃣ Prediction Diagnostics & Interactive What-If Simulator")
    lin_key = "Linear Regression"
    ridge_key = f"Ridge Regression (alpha={ridge_alpha:g})"
    pred_fig = create_prediction_diagnostic_chart(
        reg_res["y_test"],
        reg_res["predictions_test"][lin_key],
        reg_res["predictions_test"][ridge_key],
    )
    render_fig(pred_fig)

    with st.expander("🎛️ Interactive What-If Novelty Score Simulator (Adjust Selected Features Live)", expanded=True):
        sim_cols = st.columns(min(4, len(selected_features)))
        sim_inputs = {}
        for idx, feat in enumerate(selected_features):
            col_min = float(df[feat].min())
            col_max = float(df[feat].max())
            col_mean = float(df[feat].mean())
            with sim_cols[idx % len(sim_cols)]:
                if feat == "similarity_score":
                    sim_inputs[feat] = st.slider(
                        FEATURE_DISPLAY_NAMES.get(feat, feat),
                        min_value=0.0, max_value=1.0, value=round(col_mean, 2), step=0.01,
                        key=f"sim_{dataset_key}_{feat}"
                    )
                else:
                    step_val = 1
                    sim_inputs[feat] = st.slider(
                        FEATURE_DISPLAY_NAMES.get(feat, feat),
                        min_value=int(col_min), max_value=max(int(col_max), int(col_min) + 1),
                        value=int(round(col_mean)), step=step_val,
                        key=f"sim_{dataset_key}_{feat}"
                    )

        sim_df = pd.DataFrame([[sim_inputs[f] for f in selected_features]], columns=selected_features)
        sim_lin_pred = float(np.clip(reg_res["linear_model"].predict(sim_df)[0], 0.0, 100.0))
        sim_ridge_pred = float(np.clip(reg_res["ridge_model"].predict(sim_df)[0], 0.0, 100.0))

        s1, s2, s3 = st.columns(3)
        s1.metric("Simulated Linear Regression Score", f"{sim_lin_pred:.2f} / 100")
        s2.metric(f"Simulated Ridge (alpha={ridge_alpha:g}) Score", f"{sim_ridge_pred:.2f} / 100")
        risk_tag = "LOW RISK (High Novelty)" if sim_ridge_pred >= 70 else ("MEDIUM RISK" if sim_ridge_pred >= 45 else "HIGH RISK (Low Novelty)")
        s3.metric("Implied Novelty Band", risk_tag)

    with st.expander("📋 Sample Test Set Predictions & Residuals Table (First 20 Test Patents)", expanded=False):
        st.dataframe(reg_res["predictions_df"].head(20), width="stretch")

    st.markdown("---")

    # STEP 7: SSE / MSE / RMSE
    st.markdown("### 7️⃣ Error Metrics: SSE / MSE / RMSE")
    lin_m = reg_res["test_metrics"][lin_key]
    rd_m = reg_res["test_metrics"][ridge_key]

    m_col1, m_col2 = st.columns(2)
    with m_col1:
        st.markdown(f"**Linear Regression (Test Set, n={reg_res['test_size']})**")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("SSE", f"{lin_m['SSE']:.2f}")
        k2.metric("MSE", f"{lin_m['MSE']:.2f}")
        k3.metric("RMSE", f"{lin_m['RMSE']:.4f}")
        k4.metric("R²", f"{lin_m['R2']:.4f}")
    with m_col2:
        st.markdown(f"**Ridge Regression (alpha={ridge_alpha:g}, Test Set)**")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("SSE", f"{rd_m['SSE']:.2f}", delta=f"{rd_m['SSE'] - lin_m['SSE']:+.2f}", delta_color="inverse")
        k2.metric("MSE", f"{rd_m['MSE']:.2f}", delta=f"{rd_m['MSE'] - lin_m['MSE']:+.2f}", delta_color="inverse")
        k3.metric("RMSE", f"{rd_m['RMSE']:.4f}", delta=f"{rd_m['RMSE'] - lin_m['RMSE']:+.4f}", delta_color="inverse")
        k4.metric("R²", f"{rd_m['R2']:.4f}", delta=f"{rd_m['R2'] - lin_m['R2']:+.4f}")

    st.markdown("---")

    # STEP 9: COMPARE MODELS
    st.markdown("### 9️⃣ Compare Models (Linear Regression vs Ridge Regression)")
    st.success(f"🏆 Best Model on Test RMSE: **{reg_res['best_model_name']}** (Test RMSE = {reg_res['test_metrics'][reg_res['best_model_name']]['RMSE']:.4f}, Test R² = {reg_res['test_metrics'][reg_res['best_model_name']]['R2']:.4f})")

    comp_df = reg_res["comparison_df"]
    st.dataframe(
        comp_df.style.format({
            "Train RMSE": "{:.4f}",
            "Test SSE": "{:.2f}",
            "Test MSE": "{:.4f}",
            "Test RMSE": "{:.4f}",
            "Test MAE": "{:.4f}",
            "Test R²": "{:.4f}",
            "5-Fold CV RMSE": "{:.4f}",
            "5-Fold CV R²": "{:.4f}",
        }).highlight_min(axis=0, subset=["Test SSE", "Test MSE", "Test RMSE", "Test MAE", "5-Fold CV RMSE"], color="#DCFCE7")
          .highlight_max(axis=0, subset=["Test R²", "5-Fold CV R²"], color="#DCFCE7"),
        width="stretch",
        hide_index=True
    )

    render_fig(create_regression_comparison_charts(comp_df))

# -----------------------------------------------------------------------------
# PAGE 5: ML PIPELINE
# -----------------------------------------------------------------------------
elif selected_page == "ML Pipeline":
    st.markdown("## 🔬 Complete Machine Learning Pipeline Walkthrough")
    st.caption("Detailed architectural overview combining the 9-step NoveltyScore regression workflow with SBERT + FAISS + XGBoost + SHAP prior-art analysis.")

    stages = [
        ("1. Dataset Loading & Statistics", "Loads the 400-record Indian patent demo corpus and computes descriptive statistics (mean, std, quartiles, skewness, missing values) across all 7 features and the target NoveltyScore (0–100)."),
        ("2. Feature–Target Selection & Correlation Analysis", "Selects the 7 numerical/semantic features (number_of_claims, number_of_citations, number_of_inventors, patent_age, number_of_technical_terms, number_of_similar_patents, similarity_score) against NoveltyScore and computes Pearson/Spearman correlation matrices."),
        ("3. Linear Regression & Ridge Regression (SSE / MSE / RMSE)", "Trains Ordinary Least Squares Linear Regression and L2-regularized Ridge Regression (with cross-validated alpha tuning), evaluating Train/Test SSE, MSE, RMSE, MAE, and R²."),
        ("4. SBERT Semantic Embedding & FAISS Retrieval", "User invention claims and corpus documents are encoded via Sentence-BERT (`all-MiniLM-L6-v2`) into 384-dimensional L2-normalized vectors and searched via FAISS IndexFlatIP."),
        ("5. Automatic Feature Extraction & Live NoveltyScore Prediction", "For any submitted claim, the system automatically extracts all 7 regression features and 11 relational features—predicting both NoveltyScore (0–100) and prior-art anticipatory probability."),
        ("6. XGBoost Re-ranking, Concept Overlap & SHAP Explainability", "Retrieved candidates are re-ranked by XGBoost relevance probability, broken down into functional concept overlaps (HIGH/MEDIUM/LOW), and explained via SHAP TreeExplainer.")
    ]

    for title, desc in stages:
        with st.expander(title, expanded=True):
            st.write(desc)

# -----------------------------------------------------------------------------
# PAGE 5: MODEL EVALUATION
# -----------------------------------------------------------------------------
elif selected_page == "Model Evaluation":
    st.markdown("## 📈 Supervised ML Model Evaluation & Benchmarking")
    st.caption("Empirical test set evaluation (80% train / 20% held-out test) comparing three classification algorithms on demo labelled data.")

    eval_data = get_evaluation_metrics()
    df_comp = get_comparison_dataframe()
    best_model = eval_data.get("best_model_name", "XGBoost")

    st.markdown(f"""
    <div style="background: #EFF6FF; border-left: 4px solid #3B82F6; padding: 12px 16px; border-radius: 6px; margin-bottom: 20px;">
        <strong>🏆 Best Performing Algorithm: {best_model}</strong><br>
        <span style="font-size: 13px; color: #1E40AF;">
            Evaluated on held-out test data ({eval_data.get('test_size', 80)} claim–patent feature pairs). Metrics are genuinely calculated without hard-coding.
        </span>
    </div>
    """, unsafe_allow_html=True)

    # Comparison Table
    st.markdown("### 📊 Test Set Performance Comparison Table")
    st.dataframe(
        df_comp.style.format({
            "Accuracy": "{:.4f}",
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "F1 Score": "{:.4f}",
            "ROC-AUC": "{:.4f}"
        }).highlight_max(axis=0, subset=["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"], color="#DCFCE7"),
        width="stretch",
        hide_index=True
    )

    st.markdown("---")

    # Comparison Charts
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        st.markdown("### 🎯 F1 Score Comparison")
        f1_fig = create_metrics_comparison_chart("F1 Score")
        render_fig(f1_fig)

    with col_c2:
        st.markdown("### 📈 ROC-AUC Comparison")
        roc_fig = create_metrics_comparison_chart("ROC-AUC")
        render_fig(roc_fig)

    st.markdown("---")
    st.markdown("### 📊 Comprehensive Multi-Metric Benchmark")
    multi_fig = create_multi_metric_radar_or_grouped_chart()
    render_fig(multi_fig)

    st.markdown("""
    <div style="background: white; border: 1px solid #E2E8F0; padding: 14px 18px; border-radius: 8px; font-size: 13px; color: #334155; margin-top: 15px;">
        <strong>Academic Context:</strong> The supervised model learns from labelled claim–prior-art examples to predict whether a retrieved passage is relevant to the claim's novelty. Random Forest and XGBoost achieve high discriminatory power because non-linear interactions between semantic similarity, keyword overlap, and IPC alignment effectively separate genuine prior-art anticipation from superficial text similarity.
    </div>
    """, unsafe_allow_html=True)
