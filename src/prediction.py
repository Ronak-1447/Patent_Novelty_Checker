"""
End-to-End Prediction and Explainability Pipeline for Patent Novelty Checker.
Executes:
1. SBERT Query Embedding
2. FAISS Top-5 Prior-Art Retrieval
3. Automatic 11-Feature Extraction
4. Supervised XGBoost Inference & Relevance Probability Scoring
5. Automatic Novelty-Risk Assessment (LOW, MEDIUM, HIGH)
6. Feature-Level Concept Overlap Analysis
7. SHAP Feature Contribution & Explanation Chart Generation
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_loader import load_patent_dataset, DATASET_CONFIGS
from src.embeddings import generate_corpus_embeddings, embed_claim, get_embedding_model
from src.retrieval import PriorArtRetriever
from src.feature_engineering import (
    extract_pair_features,
    extract_claim_regression_features,
    FEATURE_COLUMNS,
    features_dict_to_dataframe,
)
from src.model_training import TRAINED_MODEL_PATH, METRICS_PATH, train_and_evaluate_all_models
from src.feature_analysis import extract_claim_concepts, analyze_concept_overlap
from src.regression_pipeline import predict_novelty_score

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

_pipeline_cache = {}
_shared_classifier = {"model": None, "explainer": None}

def get_pipeline(dataset_key: str = "real"):
    """Lazily loads or initializes all pipeline artifacts for the selected dataset ('real' or 'demo')."""
    global _pipeline_cache, _shared_classifier
    if _shared_classifier["model"] is None:
        if not os.path.exists(TRAINED_MODEL_PATH):
            train_and_evaluate_all_models()
        _shared_classifier["model"] = joblib.load(TRAINED_MODEL_PATH)
        if SHAP_AVAILABLE:
            try:
                _shared_classifier["explainer"] = shap.TreeExplainer(_shared_classifier["model"])
            except Exception:
                _shared_classifier["explainer"] = None

    if dataset_key not in _pipeline_cache:
        patent_df = load_patent_dataset(dataset_key=dataset_key)
        cache_filename = DATASET_CONFIGS.get(dataset_key, DATASET_CONFIGS["real"])["embeddings_cache"]
        corpus_embeddings = generate_corpus_embeddings(patent_df, cache_filename=cache_filename)
        retriever = PriorArtRetriever(corpus_embeddings, patent_df)
        _pipeline_cache[dataset_key] = {
            "retriever": retriever,
            "model": _shared_classifier["model"],
            "patent_df": patent_df,
            "corpus_embeddings": corpus_embeddings,
            "explainer": _shared_classifier["explainer"],
            "dataset_key": dataset_key,
        }

    return _pipeline_cache[dataset_key]

def calculate_novelty_risk(candidates: list[dict]) -> dict:
    """
    Dynamically computes overall novelty risk based on retrieved prior art relevance probabilities.
    Labels: LOW RISK, MEDIUM RISK, HIGH RISK.
    """
    if not candidates:
        return {
            "risk_level": "LOW",
            "badge_color": "#10B981",
            "summary": "No close prior-art documents retrieved in the demo corpus.",
            "max_relevance": 0.0,
            "max_similarity": 0.0
        }

    max_rel = max(c["ml_relevance_prob"] for c in candidates)
    max_sim = max(c["similarity_score"] for c in candidates)

    if max_rel >= 0.70 and max_sim >= 0.35 or (max_rel >= 0.55 and max_sim >= 0.70):
        risk_level = "HIGH"
        badge_color = "#EF4444"
        summary = f"Prior-art relevance indicates HIGH novelty risk (Peak ML relevance: {max_rel:.1%}, Semantic similarity: {max_sim:.1%}). Multiple close disclosures found."
    elif (max_rel >= 0.40 and max_sim >= 0.28) or max_sim >= 0.52:
        risk_level = "MEDIUM"
        badge_color = "#F59E0B"
        summary = f"Prior-art relevance indicates MEDIUM novelty risk (Peak ML relevance: {max_rel:.1%}, Semantic similarity: {max_sim:.1%}). Related technical concepts exist in the corpus."
    else:
        risk_level = "LOW"
        badge_color = "#10B981"
        summary = f"Prior-art relevance indicates LOW novelty risk (Peak ML relevance: {max_rel:.1%}, Semantic similarity: {max_sim:.1%}). Novel combination or sparse prior art."

    return {
        "risk_level": risk_level,
        "badge_color": badge_color,
        "summary": summary,
        "max_relevance": round(float(max_rel), 4),
        "max_similarity": round(float(max_sim), 4),
        "disclaimer": "Prototype ML estimate — not a legal determination."
    }

def generate_explanation_chart(top_candidate_features: pd.DataFrame, model, explainer=None):
    """
    Generates a horizontal bar chart showing the factors that influenced the ML prediction.
    Uses SHAP local contribution values if available; otherwise falls back to model feature importances.
    """
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=120)

    use_shap = False
    if explainer is not None:
        try:
            shap_values = explainer.shap_values(top_candidate_features)
            # For binary classification with XGBoost, shap_values can be array of shape (1, n_features) or list
            if isinstance(shap_values, list):
                vals = shap_values[1][0] if len(shap_values) > 1 else shap_values[0][0]
            else:
                vals = shap_values[0] if shap_values.ndim > 1 else shap_values
            
            feat_contribs = pd.DataFrame({
                "Feature": FEATURE_COLUMNS,
                "Contribution": vals
            }).sort_values(by="Contribution", ascending=True)
            use_shap = True
        except Exception:
            use_shap = False

    if not use_shap:
        # Fallback to model feature importances
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        else:
            importances = np.ones(len(FEATURE_COLUMNS)) / len(FEATURE_COLUMNS)
            
        feat_contribs = pd.DataFrame({
            "Feature": FEATURE_COLUMNS,
            "Contribution": importances
        }).sort_values(by="Contribution", ascending=True)

    # Clean display names
    display_names = {
        "semantic_similarity": "SBERT Semantic Similarity",
        "keyword_overlap": "Keyword Token Overlap",
        "technical_term_overlap": "Technical Term Overlap",
        "max_chunk_similarity": "Peak Sentence Similarity",
        "ipc_match": "IPC Classification Match",
        "cpc_match": "CPC Subclass Alignment",
        "claim_length_difference": "Claim Length Discrepancy",
        "patent_age": "Prior-Art Document Age",
        "number_of_citations": "Citation Frequency",
        "number_of_claims": "Prior-Art Claim Breadth",
        "number_of_inventors": "Inventor Team Size"
    }
    feat_contribs["FeatureName"] = feat_contribs["Feature"].map(lambda x: display_names.get(x, x))

    colors = ["#EF4444" if val > 0 else "#3B82F6" for val in feat_contribs["Contribution"]] if use_shap else "#7C3AED"

    bars = ax.barh(feat_contribs["FeatureName"], feat_contribs["Contribution"], color=colors, height=0.65, edgecolor="black", linewidth=0.6)
    
    title_text = "SHAP Local Feature Contributions (Top Retrieved Prior Art)" if use_shap else "Supervised Model Feature Importance (Influencing Factors)"
    ax.set_title(title_text, fontsize=12, fontweight="bold", pad=10, color="#0F172A")
    ax.set_xlabel("Impact on Prior-Art Relevance Prediction" if use_shap else "Global Importance Weight", fontsize=10, fontweight="600", labelpad=6, color="#334155")
    
    if use_shap:
        ax.axvline(x=0, color="#64748B", linestyle="--", linewidth=1.0)
        
    plt.tight_layout()
    return fig

import re

TECHNICAL_INDICATOR_WORDS = {
    "system", "method", "apparatus", "device", "sensor", "circuit", "composition",
    "process", "module", "controller", "algorithm", "network", "platform", "engine",
    "machine", "robot", "drone", "helmet", "battery", "electrolyte", "solar", "radar",
    "optical", "wireless", "neural", "quantum", "microcontroller", "monitoring",
    "detecting", "predicting", "controlling", "generating", "transmitting", "comprising",
    "configured", "wherein", "using", "based", "automatic", "automated", "autonomous",
    "smart", "electric", "thermal", "mechanical", "chemical", "biological", "medical",
    "diagnostic", "agricultural", "irrigation", "cleaning", "braking", "charging",
    "encryption", "blockchain", "display", "antenna", "laser", "valve", "motor",
    "polymer", "alloy", "membrane", "electrode", "substrate", "memory", "processor"
}


MIN_CLAIM_WORDS = 5


def validate_claim_input(claim_text: str) -> dict:
    """
    Validates that the user input contains at least 5 words and resembles
    an invention claim or technical description rather than a name or brief phrase.
    """
    text = (claim_text or "").strip()
    if not text:
        return {
            "is_valid": False,
            "level": "error",
            "word_count": 0,
            "reason": f"Please enter an invention claim of at least {MIN_CLAIM_WORDS} words before running a novelty check."
        }

    words = re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", text)
    alpha_words = [w for w in words if any(ch.isalpha() for ch in w)]
    meaningful_words = [w for w in alpha_words if len(w) >= 2]
    word_count = len(alpha_words)
    lower_words = {w.lower() for w in alpha_words}
    has_tech_word = bool(lower_words & TECHNICAL_INDICATOR_WORDS)

    if word_count < MIN_CLAIM_WORDS or len(meaningful_words) < 4:
        return {
            "is_valid": False,
            "level": "error",
            "word_count": word_count,
            "reason": (
                f"Input rejected: {word_count} word{'s' if word_count != 1 else ''} entered, "
                f"but at least {MIN_CLAIM_WORDS} valid words are required. "
                "Please describe a technical invention, apparatus, or method "
                "(for example: 'A smart protective helmet detects rider fatigue using eye movement tracking.')."
            )
        }

    if not has_tech_word:
        return {
            "is_valid": True,
            "level": "warning",
            "word_count": word_count,
            "reason": f"Input has {MIN_CLAIM_WORDS}+ words, though no standard technical/patent keywords were detected. Results will reflect semantic similarity only."
        }

    return {"is_valid": True, "level": "ok", "word_count": word_count, "reason": ""}


def run_patent_novelty_check(claim_text: str, top_k: int = 5, dataset_key: str = "real") -> dict:
    """
    Full end-to-end pipeline execution for a user claim:
    Input -> Validation (>= 5 words) -> SBERT -> FAISS -> Feature Extraction -> ML Model -> Ranking -> Risk -> Overlap -> SHAP.
    """
    validation = validate_claim_input(claim_text)
    if not validation["is_valid"]:
        raise ValueError(validation["reason"])

    pipeline = get_pipeline(dataset_key=dataset_key)
    retriever = pipeline["retriever"]
    model = pipeline["model"]
    explainer = pipeline["explainer"]
    emb_model = get_embedding_model()

    # 1. Encode query claim
    q_emb = embed_claim(claim_text)

    # 2. FAISS Prior-Art Retrieval
    retrieved_raw = retriever.retrieve(q_emb, top_k=top_k)

    # 3. Automatically extract features for each (Claim, Retrieved Patent) pair
    features_list = []
    for cand in retrieved_raw:
        feat = extract_pair_features(
            claim_text=claim_text,
            patent_record=cand,
            semantic_similarity=cand["similarity_score"],
            embedding_model=emb_model
        )
        features_list.append(feat)

    features_df = features_dict_to_dataframe(features_list)

    # 4. Supervised ML Prediction (Prior-Art Relevance Probabilities)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(features_df)[:, 1]
    else:
        probs = model.predict(features_df)

    # 5. Enrich candidate records with ML prediction and features
    candidates = []
    for i, cand in enumerate(retrieved_raw):
        c = dict(cand)
        c["ml_relevance_prob"] = round(float(probs[i]), 4)
        c["features"] = features_list[i]
        candidates.append(c)

    # Re-rank candidates by ML relevance probability (or combined score)
    candidates.sort(key=lambda x: x["ml_relevance_prob"], reverse=True)

    # 6. Novelty Risk Assessment
    risk_assessment = calculate_novelty_risk(candidates)

    # 7. Feature-Level Concept Overlap
    concepts = extract_claim_concepts(claim_text)
    top_doc_text = ""
    if candidates:
        top_cand = candidates[0]
        top_doc_text = f"{top_cand['title']} {top_cand['abstract']} {top_cand['claims']}"
    
    concept_overlaps = analyze_concept_overlap(concepts, top_doc_text)

    # 8. SHAP Explanation Figure
    explanation_fig = None
    if candidates:
        top_feat_df = features_df.iloc[[0]]
        explanation_fig = generate_explanation_chart(top_feat_df, model, explainer)

    # 9. Regression Novelty Score (0-100) using Linear & Ridge Regression on the 7 features
    regression_features = extract_claim_regression_features(
        claim_text=claim_text,
        retrieved_candidates=candidates,
        corpus_embeddings=pipeline.get("corpus_embeddings"),
        query_embedding=q_emb,
    )
    novelty_score_pred = predict_novelty_score(regression_features, dataset_key=dataset_key)

    return {
        "claim": claim_text,
        "novelty_risk": risk_assessment,
        "novelty_score": novelty_score_pred,
        "regression_features": regression_features,
        "candidates": candidates,
        "features_df": features_df,
        "concept_overlaps": concept_overlaps,
        "explanation_fig": explanation_fig
    }

if __name__ == "__main__":
    test_q = "A smart helmet detects rider fatigue using eye movement and automatically sends an emergency alert."
    res = run_patent_novelty_check(test_q)
    print("\n--- NOVELTY CHECK RESULTS ---")
    print(f"Risk Level: {res['novelty_risk']['risk_level']}")
    print(f"Summary: {res['novelty_risk']['summary']}")
    print(f"Top Candidate: {res['candidates'][0]['publication_number']} | Sim: {res['candidates'][0]['similarity_score']} | ML Relevance: {res['candidates'][0]['ml_relevance_prob']}")
    print("\nConcept Overlap Analysis:")
    for co in res["concept_overlaps"]:
        print(f"  [{co['level']}] {co['concept']} -> Score: {co['similarity_score']}")
