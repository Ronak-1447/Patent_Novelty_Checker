"""
SBERT Semantic Embeddings Module for Patent Novelty Checker.
Uses 'all-MiniLM-L6-v2' to encode patent texts (Title + Abstract + Claims)
and user invention claims into 384-dimensional dense semantic representations.
Includes caching mechanism for rapid local loading.
"""

import os
import numpy as np
import pandas as pd
import torch

# Suppress verbose TensorFlow / oneDNN messages if imported downstream
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
EMBEDDINGS_CACHE_PATH = os.path.join(MODELS_DIR, "patent_embeddings.npy")

_model_instance = None

def get_embedding_model():
    """Singleton getter for SentenceTransformer model."""
    global _model_instance
    if _model_instance is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _model_instance = SentenceTransformer(MODEL_NAME, device=device)
    return _model_instance

def build_combined_patent_text(df: pd.DataFrame) -> list[str]:
    """Combines Title, Abstract, and Claims into a cohesive text representation."""
    texts = []
    for _, row in df.iterrows():
        combined = f"Title: {row['title']}. Abstract: {row['abstract']} Claims: {row['claims']}"
        texts.append(combined)
    return texts

def generate_corpus_embeddings(
    df: pd.DataFrame,
    force_recompute: bool = False,
    cache_filename: str = "patent_embeddings.npy"
) -> np.ndarray:
    """
    Computes or loads cached SBERT embeddings for all patents in the corpus.
    Embeddings are L2-normalized so dot products equal cosine similarity.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    cache_path = os.path.join(MODELS_DIR, cache_filename)

    if os.path.exists(cache_path) and not force_recompute:
        embeddings = np.load(cache_path)
        if embeddings.shape[0] == len(df):
            return embeddings

    model = get_embedding_model()
    texts = build_combined_patent_text(df)

    # Compute embeddings with normalize_embeddings=True for direct cosine similarity
    embeddings = model.encode(texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True)
    embeddings = np.asarray(embeddings, dtype=np.float32)

    np.save(cache_path, embeddings)
    return embeddings

def embed_claim(claim_text: str) -> np.ndarray:
    """Encodes a single user claim into a normalized 384-dimensional vector."""
    model = get_embedding_model()
    embedding = model.encode([claim_text], normalize_embeddings=True)
    return np.asarray(embedding, dtype=np.float32)

if __name__ == "__main__":
    from data_loader import load_patent_dataset
    df = load_patent_dataset()
    embs = generate_corpus_embeddings(df, force_recompute=True)
    print(f"Generated embeddings shape: {embs.shape}")
    sample_query = "A smart helmet detects rider fatigue using eye movement and sends an emergency alert."
    q_emb = embed_claim(sample_query)
    print(f"Query embedding shape: {q_emb.shape}")
    sims = np.dot(embs, q_emb.T).flatten()
    print(f"Top 3 similarity scores: {np.sort(sims)[-3:][::-1]}")
