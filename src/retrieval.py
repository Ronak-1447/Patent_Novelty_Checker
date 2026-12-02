"""
Prior-Art Retrieval Module for Patent Novelty Checker.
Uses FAISS IndexFlatIP (Inner Product on L2-normalized SBERT vectors = Cosine Similarity)
with an automatic fallback to scikit-learn cosine similarity if FAISS is unavailable.
NOTE: FAISS is strictly the high-dimensional vector retrieval component, NOT the ML prediction model.
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

class PriorArtRetriever:
    """FAISS-based dense vector index for fast semantic prior art retrieval."""
    
    def __init__(self, corpus_embeddings: np.ndarray, patent_df: pd.DataFrame):
        self.patent_df = patent_df.reset_index(drop=True)
        self.embeddings = corpus_embeddings.astype(np.float32)
        self.dimension = corpus_embeddings.shape[1]
        self.index = None
        self._build_index()

    def _build_index(self):
        """Initializes the FAISS index or prepares cosine matrix."""
        if FAISS_AVAILABLE:
            # IndexFlatIP performs inner product search. Since embeddings are L2 normalized,
            # inner product is identical to exact cosine similarity.
            self.index = faiss.IndexFlatIP(self.dimension)
            self.index.add(self.embeddings)
        else:
            self.index = None

    def retrieve(self, query_embedding: np.ndarray, top_k: int = 5) -> list[dict]:
        """
        Retrieves top_k nearest Indian patent documents for the given query vector.
        Returns formatted list of candidate records with similarity scores and snippets.
        """
        query_vector = np.asarray(query_embedding, dtype=np.float32)
        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)

        if FAISS_AVAILABLE and self.index is not None:
            distances, indices = self.index.search(query_vector, top_k)
            scores = distances[0]
            top_indices = indices[0]
        else:
            # Fallback to scikit-learn cosine similarity
            sims = cosine_similarity(query_vector, self.embeddings)[0]
            top_indices = np.argsort(sims)[::-1][:top_k]
            scores = sims[top_indices]

        results = []
        for rank, (idx, score) in enumerate(zip(top_indices, scores), start=1):
            if idx < 0 or idx >= len(self.patent_df):
                continue
            row = self.patent_df.iloc[idx]
            
            # Extract most relevant snippet from abstract or claim
            abstract = str(row.get("abstract", ""))
            claims = str(row.get("claims", ""))
            snippet = abstract[:280] + "..." if len(abstract) > 280 else abstract
            
            results.append({
                "rank": rank,
                "index": int(idx),
                "publication_number": row.get("publication_number", ""),
                "title": row.get("title", ""),
                "similarity_score": round(float(score), 4),
                "ipc_code": row.get("ipc_code", ""),
                "cpc_code": row.get("cpc_code", ""),
                "domain": row.get("domain", ""),
                "filing_date": row.get("filing_date", ""),
                "publication_date": row.get("publication_date", ""),
                "number_of_claims": int(row.get("number_of_claims", 0)),
                "number_of_citations": int(row.get("number_of_citations", 0)),
                "number_of_inventors": int(row.get("number_of_inventors", 0)),
                "abstract": abstract,
                "claims": claims,
                "snippet": snippet
            })

        return results

if __name__ == "__main__":
    from data_loader import load_patent_dataset
    from embeddings import generate_corpus_embeddings, embed_claim
    
    df = load_patent_dataset()
    embs = generate_corpus_embeddings(df)
    retriever = PriorArtRetriever(embs, df)
    
    test_claim = "A smart helmet detects rider fatigue using eye movement and automatically sends an emergency alert."
    q_emb = embed_claim(test_claim)
    top_candidates = retriever.retrieve(q_emb, top_k=5)
    
    print(f"Retrieved {len(top_candidates)} candidates via FAISS:")
    for cand in top_candidates:
        print(f"Rank {cand['rank']}: {cand['publication_number']} | Sim: {cand['similarity_score']} | {cand['title']}")
