"""
Feature-Level Claim Overlap Analysis Module for Patent Novelty Checker.
Extracts core functional concepts from the user's claim and evaluates the semantic
overlap of each concept against retrieved Indian prior-art documents.
Label categories: HIGH OVERLAP, MEDIUM OVERLAP, LOW OVERLAP.
NOTE: These are retrieval-based evidence indicators, NOT legal novelty decisions.
"""

import os
import sys
import re
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from sklearn.metrics.pairwise import cosine_similarity
from src.embeddings import get_embedding_model

COMMON_PHRASE_DELIMITERS = [
    r"\busing\b", r"\bcomprising\b", r"\bconfigured to\b", r"\bby\b",
    r"\band\b", r"\bwith\b", r"\bfor\b", r"\bwherein\b", r"\bcapable of\b",
    r"\bto automatically\b", r"\bautomatically\b", r"\bbased on\b", r"\bcoupled to\b"
]

def extract_claim_concepts(claim_text: str) -> list[str]:
    """
    Deconstructs a user invention claim into 3 to 6 key technical concepts / functional elements.
    Uses regex boundary splitting combined with substantive phrase filtering.
    """
    clean_text = claim_text.strip().rstrip(".")
    # Split by commas, semicolons, or key connector conjunctions
    pattern = "|".join(COMMON_PHRASE_DELIMITERS + [r",", r";"])
    raw_segments = re.split(pattern, clean_text, flags=re.IGNORECASE)
    
    concepts = []
    for seg in raw_segments:
        s = seg.strip()
        # Remove leading articles
        s = re.sub(r"^(a|an|the|said|such)\s+", "", s, flags=re.IGNORECASE).strip()
        words = s.split()
        if len(words) >= 2 and len(s) > 7:
            concepts.append(s.capitalize())

    # Fallback if too few concepts detected: extract 2-3 word chunks
    if len(concepts) < 2:
        words = clean_text.split()
        if len(words) > 6:
            mid = len(words) // 2
            c1 = " ".join(words[:mid])
            c2 = " ".join(words[mid:])
            concepts = [c1.capitalize(), c2.capitalize()]
        else:
            concepts = [clean_text.capitalize()]

    # Limit to top 5 distinct concepts
    seen = set()
    deduped = []
    for c in concepts:
        c_low = c.lower()
        if c_low not in seen:
            seen.add(c_low)
            deduped.append(c)
            
    return deduped[:5]

def analyze_concept_overlap(claim_concepts: list[str], patent_text: str) -> list[dict]:
    """
    Assesses the overlap level (HIGH, MEDIUM, LOW) of each concept against the patent text.
    Uses SBERT sentence embedding similarity combined with substring term matching.
    """
    model = get_embedding_model()
    
    # Split patent text into candidate sentences
    sentences = [s.strip() for s in re.split(r"[.?!;\n]+", patent_text) if len(s.strip()) > 15]
    if not sentences:
        sentences = [patent_text[:300]]
        
    concept_embs = model.encode(claim_concepts, normalize_embeddings=True)
    sentence_embs = model.encode(sentences[:20], normalize_embeddings=True)
    
    # Cosine similarity matrix: (num_concepts, num_sentences)
    sim_matrix = cosine_similarity(concept_embs, sentence_embs)
    
    doc_lower = patent_text.lower()
    results = []

    for i, concept in enumerate(claim_concepts):
        max_sim = float(np.max(sim_matrix[i]))
        best_sent_idx = int(np.argmax(sim_matrix[i]))
        best_sentence = sentences[best_sent_idx]
        
        # Check direct keyword or phrase occurrence
        c_words = [w.lower() for w in re.findall(r"\b[a-zA-Z]{3,}\b", concept)]
        matches_found = [w for w in c_words if w in doc_lower]
        kw_ratio = len(matches_found) / max(len(c_words), 1)

        # Composite score
        composite_score = (0.65 * max_sim) + (0.35 * kw_ratio)

        if composite_score >= 0.65 or (kw_ratio >= 0.75 and max_sim >= 0.50):
            level = "HIGH OVERLAP"
            badge_class = "high"
            description = "Substantially anticipated in retrieved text"
        elif composite_score >= 0.45 or kw_ratio >= 0.50:
            level = "MEDIUM OVERLAP"
            badge_class = "medium"
            description = "Partially described or conceptually related"
        else:
            level = "LOW OVERLAP"
            badge_class = "low"
            description = "Little to no direct disclosure identified"

        results.append({
            "concept": concept,
            "level": level,
            "badge_class": badge_class,
            "similarity_score": round(composite_score, 3),
            "matched_snippet": best_sentence[:180] + ("..." if len(best_sentence) > 180 else ""),
            "description": description
        })

    return results

if __name__ == "__main__":
    sample_claim = "A smart helmet detects rider fatigue using eye movement and automatically sends an emergency alert."
    sample_prior_art = """
    A smart protective helmet assembly configured to monitor rider alertness and automate post-collision
    emergency responses. Miniature infrared cameras track rider ocular blink patterns to detect severe
    fatigue and eyelid closure. An integrated processor calculates PERCLOS fatigue index and triggers
    an automated cellular emergency distress packet with GPS coordinates.
    """
    concepts = extract_claim_concepts(sample_claim)
    print("Extracted Concepts:", concepts)
    overlap = analyze_concept_overlap(concepts, sample_prior_art)
    for o in overlap:
        print(f"[{o['level']}] {o['concept']} (Score: {o['similarity_score']}) -> Snippet: {o['matched_snippet']}")
