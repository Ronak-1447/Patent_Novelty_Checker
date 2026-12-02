"""
Automatic Feature Extraction Module for Patent Novelty Checker.
Derives 11+ relational ML features automatically for any (User Claim, Retrieved Prior Art) pair.
CRITICAL: The user NEVER inputs any of these values manually.
"""

import re
import math
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.metrics.pairwise import cosine_similarity
from src.data_loader import count_technical_terms, REGRESSION_FEATURE_COLS, REGRESSION_TARGET_COL

REGRESSION_FEATURES = REGRESSION_FEATURE_COLS
REGRESSION_TARGET = REGRESSION_TARGET_COL

# Common domain keywords mapping for IPC/CPC heuristic concordance
IPC_DOMAIN_KEYWORDS = {
    "A61B": ["medical", "cardiac", "ecg", "heart", "health", "optical", "glucose", "diagnostic", "blood", "patient", "retinopathy"],
    "A61H": ["orthopedic", "brace", "exoskeleton", "rehabilitation", "knee", "joint", "muscle", "damper"],
    "A01G": ["irrigation", "soil", "moisture", "drip", "water", "crop", "plant", "agriculture"],
    "A01M": ["drone", "spray", "pest", "uav", "herbicide", "crop", "spectral", "vegetation"],
    "A01B": ["weed", "tractor", "tillage", "cultivator", "seedling"],
    "B62J": ["helmet", "rider", "motorcycle", "bike", "protective", "fatigue", "eyelid", "crash"],
    "B60L": ["regenerative", "braking", "autorickshaw", "supercapacitor", "electric", "traction"],
    "B60W": ["vehicle", "driver", "blind-spot", "radar", "collision", "alert", "speed"],
    "H01M": ["battery", "thermal", "electrolyte", "solid-state", "lithium", "sodium", "cell"],
    "H02S": ["solar", "photovoltaic", "cleaning", "panel", "dust", "soiling"],
    "H04L": ["mesh", "lora", "lorawan", "pipeline", "leak", "acoustic", "sensor", "iot"],
    "H05B": ["streetlight", "lighting", "led", "pedestrian", "air", "quality", "pollution"],
    "G01R": ["meter", "power", "energy", "load", "nilm", "appliance", "harmonic"],
    "H02M": ["gan", "power", "converter", "transistor", "switching", "thermal"],
    "G06F": ["watchdog", "redundancy", "fault", "federated", "privacy", "encryption", "clinical"],
    "G06Q": ["blockchain", "supply", "chain", "counterfeit", "nfc", "token", "tracking"],
    "G06N": ["neural", "quantization", "microcontroller", "edge", "model", "ai", "deep"]
}

STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "aren't", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both",
    "but", "by", "can", "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does",
    "doesn't", "doing", "don't", "down", "during", "each", "few", "for", "from", "further", "had",
    "hadn't", "has", "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her",
    "here", "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i", "i'd",
    "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's", "its", "itself",
    "let's", "me", "more", "most", "mustn't", "my", "myself", "no", "nor", "not", "of", "off",
    "on", "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over",
    "own", "same", "shan't", "she", "she'd", "she'll", "she's", "should", "shouldn't", "so",
    "some", "such", "than", "that", "that's", "the", "their", "theirs", "them", "themselves",
    "then", "there", "there's", "these", "they", "they'd", "they'll", "they're", "they've",
    "this", "those", "through", "to", "too", "under", "until", "up", "very", "was", "wasn't",
    "we", "we'd", "we'll", "we're", "we've", "were", "weren't", "what", "what's", "when",
    "when's", "where", "where's", "which", "while", "who", "who's", "whom", "why", "why's",
    "with", "won't", "would", "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your",
    "yours", "yourself", "yourselves", "comprising", "comprises", "system", "method", "apparatus",
    "device", "said", "configured", "wherein", "including", "using", "first", "second"
}

FEATURE_COLUMNS = [
    "semantic_similarity",
    "keyword_overlap",
    "technical_term_overlap",
    "max_chunk_similarity",
    "ipc_match",
    "cpc_match",
    "claim_length_difference",
    "patent_age",
    "number_of_citations",
    "number_of_claims",
    "number_of_inventors"
]

def tokenize_clean(text: str) -> list[str]:
    """Tokenizes and removes punctuation & stopwords."""
    words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
    return [w for w in words if w not in STOPWORDS]

def extract_technical_terms(text: str) -> list[str]:
    """Extracts candidate technical n-grams and domain terms."""
    clean_tokens = tokenize_clean(text)
    bigrams = [f"{clean_tokens[i]} {clean_tokens[i+1]}" for i in range(len(clean_tokens)-1)]
    return list(set(clean_tokens + bigrams))

def compute_keyword_overlap(tokens1: list[str], tokens2: list[str]) -> float:
    """Computes Jaccard similarity over token sets."""
    s1, s2 = set(tokens1), set(tokens2)
    if not s1 or not s2:
        return 0.0
    return len(s1 & s2) / float(len(s1 | s2))

def compute_term_overlap(terms1: list[str], doc_text: str) -> float:
    """Calculates the proportion of user terms present in the document text."""
    if not terms1:
        return 0.0
    doc_lower = doc_text.lower()
    matches = sum(1 for term in terms1 if term in doc_lower)
    return matches / float(len(terms1))

def compute_ipc_cpc_match(claim_text: str, ipc_code: str, cpc_code: str) -> tuple[float, float]:
    """Calculates IPC and CPC alignment based on claim term matching."""
    claim_lower = claim_text.lower()
    best_ipc_match = 0.1
    best_cpc_match = 0.1

    ipc_prefix = ipc_code.split()[0] if " " in ipc_code else ipc_code[:4]
    if ipc_prefix in IPC_DOMAIN_KEYWORDS:
        kw_list = IPC_DOMAIN_KEYWORDS[ipc_prefix]
        match_count = sum(1 for kw in kw_list if kw in claim_lower)
        if match_count > 0:
            best_ipc_match = min(1.0, 0.35 + (match_count * 0.18))
            best_cpc_match = min(1.0, 0.40 + (match_count * 0.16))
    
    return round(best_ipc_match, 4), round(best_cpc_match, 4)

def extract_pair_features(
    claim_text: str,
    patent_record: dict,
    semantic_similarity: float,
    embedding_model=None
) -> dict:
    """
    Derives all relational features for a (claim, retrieved_patent) pair.
    Returns a dictionary of float values.
    """
    patent_title = str(patent_record.get("title", ""))
    patent_abstract = str(patent_record.get("abstract", ""))
    patent_claims = str(patent_record.get("claims", ""))
    full_patent_text = f"{patent_title} {patent_abstract} {patent_claims}"

    # 1. Tokens and terms
    claim_tokens = tokenize_clean(claim_text)
    patent_tokens = tokenize_clean(full_patent_text)
    claim_terms = extract_technical_terms(claim_text)

    # 2. Overlap metrics
    kw_overlap = compute_keyword_overlap(claim_tokens, patent_tokens)
    term_overlap = compute_term_overlap(claim_terms, full_patent_text)

    # 3. IPC / CPC alignment
    ipc_code = str(patent_record.get("ipc_code", ""))
    cpc_code = str(patent_record.get("cpc_code", ""))
    ipc_score, cpc_score = compute_ipc_cpc_match(claim_text, ipc_code, cpc_code)

    # 4. Chunk peak similarity
    # Calculate similarity with individual key sentences/claims
    max_chunk_sim = semantic_similarity
    if embedding_model is not None and len(patent_abstract) > 50:
        sentences = [s.strip() for s in re.split(r"[.?!]\s+", patent_abstract) if len(s.strip()) > 20]
        if sentences:
            sent_embs = embedding_model.encode(sentences[:5], normalize_embeddings=True)
            q_emb = embedding_model.encode([claim_text], normalize_embeddings=True)
            chunk_sims = cosine_similarity(q_emb, sent_embs)[0]
            max_chunk_sim = float(np.max(chunk_sims))

    # 5. Claim length difference (normalized)
    claim_len = len(claim_text.split())
    # Estimate first claim length of the patent
    first_claim = patent_claims.split("\n")[0] if patent_claims else patent_title
    patent_claim_len = len(first_claim.split())
    denom = max(claim_len, patent_claim_len, 1)
    claim_len_diff = abs(claim_len - patent_claim_len) / float(denom)

    # 6. Patent age (relative to 2025)
    pub_date_str = str(patent_record.get("publication_date", "2021-01-01"))
    try:
        pub_year = int(pub_date_str.split("-")[0])
        patent_age = max(1, 2025 - pub_year)
    except Exception:
        patent_age = 4

    # 7. Citations, claims, inventors
    num_citations = int(patent_record.get("number_of_citations", 5))
    num_claims = int(patent_record.get("number_of_claims", 15))
    num_inventors = int(patent_record.get("number_of_inventors", 2))

    return {
        "semantic_similarity": round(float(semantic_similarity), 4),
        "keyword_overlap": round(float(kw_overlap), 4),
        "technical_term_overlap": round(float(term_overlap), 4),
        "max_chunk_similarity": round(float(max_chunk_sim), 4),
        "ipc_match": round(float(ipc_score), 4),
        "cpc_match": round(float(cpc_score), 4),
        "claim_length_difference": round(float(claim_len_diff), 4),
        "patent_age": int(patent_age),
        "number_of_citations": int(num_citations),
        "number_of_claims": int(num_claims),
        "number_of_inventors": int(num_inventors)
    }

def features_dict_to_dataframe(features_list: list[dict]) -> pd.DataFrame:
    """Converts a list of feature dictionaries into a consistent DataFrame."""
    return pd.DataFrame(features_list)[FEATURE_COLUMNS]

def extract_claim_regression_features(
    claim_text: str,
    retrieved_candidates: list[dict],
    corpus_embeddings: np.ndarray = None,
    query_embedding: np.ndarray = None,
    similarity_threshold: float = 0.45
) -> dict:
    """
    Automatically extracts the 7 specified regression features for a user's invention claim
    to predict NoveltyScore (0-100) using Linear Regression and Ridge Regression.
    """
    # 1. Number of claims (count numbered claims or distinct sentences/clauses in input)
    numbered_claims = re.findall(r"(?:^|\n)\s*\d+\.", claim_text.strip())
    if numbered_claims:
        num_claims = len(numbered_claims)
    else:
        clauses = [s.strip() for s in re.split(r"[.;\n]+", claim_text) if len(s.strip()) > 5]
        num_claims = max(1, len(clauses))

    # 2. Number of technical terms in the user's claim
    num_tech_terms = count_technical_terms(claim_text)

    # 3. Similarity score (peak cosine similarity across retrieved prior art)
    if retrieved_candidates:
        max_sim = max(float(c.get("similarity_score", 0.0)) for c in retrieved_candidates)
    else:
        max_sim = 0.0

    # 4. Number of similar patents in the full corpus above threshold
    if corpus_embeddings is not None and query_embedding is not None:
        q_vec = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
        all_sims = (corpus_embeddings @ q_vec.T).flatten()
        num_similar_patents = int((all_sims >= similarity_threshold).sum())
        max_sim = max(max_sim, float(np.max(all_sims)))
    else:
        num_similar_patents = sum(
            1 for c in retrieved_candidates if float(c.get("similarity_score", 0.0)) >= similarity_threshold
        )

    # 5. Citations, inventors, and patent age derived from closest retrieved prior art
    if retrieved_candidates:
        relevant_cands = [c for c in retrieved_candidates if float(c.get("similarity_score", 0.0)) >= 0.40]
        if relevant_cands:
            avg_citations = float(np.mean([c.get("number_of_citations", 5) for c in relevant_cands]))
            avg_inventors = float(np.mean([c.get("number_of_inventors", 2) for c in relevant_cands]))
            top_pub_date = str(relevant_cands[0].get("publication_date", "2022-01-01"))
            try:
                pub_year = int(top_pub_date.split("-")[0])
                top_age = max(1, 2026 - pub_year)
            except Exception:
                top_age = 4
        else:
            # Sparse prior art (< 0.40 similarity): low effective citation overlap and low age penalty
            scale = max(0.0, max_sim / 0.40)
            avg_citations = float(np.mean([c.get("number_of_citations", 5) for c in retrieved_candidates])) * scale * 0.35
            avg_inventors = float(np.mean([c.get("number_of_inventors", 2) for c in retrieved_candidates]))
            top_age = 1
    else:
        avg_citations = 0.0
        avg_inventors = 2.0
        top_age = 1

    return {
        "number_of_claims": int(num_claims),
        "number_of_citations": round(avg_citations, 2),
        "number_of_inventors": int(round(avg_inventors)),
        "patent_age": int(top_age),
        "number_of_technical_terms": int(num_tech_terms),
        "number_of_similar_patents": int(num_similar_patents),
        "similarity_score": round(float(max_sim), 4)
    }

if __name__ == "__main__":
    test_claim = "A smart helmet detects rider fatigue using eye movement and automatically sends an emergency alert."
    sample_doc = {
        "title": "Intelligent Smart Protective Helmet with Driver Fatigue Eye-Blink Monitoring",
        "abstract": "A smart protective helmet assembly configured to monitor rider alertness...",
        "claims": "1. A protective smart helmet comprising an infrared optical sensor...",
        "ipc_code": "B62J 27/00",
        "cpc_code": "B62J27/00",
        "publication_date": "2021-06-15",
        "number_of_citations": 8,
        "number_of_claims": 18,
        "number_of_inventors": 3
    }
    feats = extract_pair_features(test_claim, sample_doc, semantic_similarity=0.7731)
    print("Extracted Features:")
    for k, v in feats.items():
        print(f"  {k}: {v}")
