"""
Hybrid retrieval: combines dense vector similarity (FAISS) with sparse
lexical matching (BM25) using a weighted score fusion. BM25 index is
rebuilt in-memory from the vector store's metadata on each query (fine
for the scale this template targets; swap for a persistent BM25 index
if the corpus grows large).
"""
from typing import List, Optional
from rank_bm25 import BM25Okapi
from backend.config import settings
from backend.rag.embeddings import embed_query
from backend.rag.vector_store import vector_store


def _tokenize(text: str) -> List[str]:
    return text.lower().split()


def _bm25_scores(query: str, source_filter: Optional[str] = None):
    metadata = vector_store.metadata
    indices = [
        i for i, m in enumerate(metadata)
        if not source_filter or m["source_type"] == source_filter
    ]
    if not indices:
        return []

    corpus = [_tokenize(metadata[i]["text"]) for i in indices]
    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(_tokenize(query))

    max_score = max(scores) if len(scores) and max(scores) > 0 else 1.0
    return [
        {**metadata[idx], "score": float(score) / max_score}
        for idx, score in zip(indices, scores)
    ]


def retrieve(question: str, top_k: int = None, source_filter: str = None) -> List[dict]:
    top_k = top_k or settings.TOP_K
    alpha = settings.HYBRID_ALPHA  # weight given to dense vector score

    if vector_store.index.ntotal == 0:
        return []

    # Dense results
    q_vec = embed_query(question)
    dense_results = vector_store.search(q_vec, top_k=top_k * 3, source_filter=source_filter)

    # Sparse results
    sparse_results = _bm25_scores(question, source_filter=source_filter)
    sparse_results.sort(key=lambda r: r["score"], reverse=True)
    sparse_results = sparse_results[: top_k * 3]

    # Fuse by text key
    fused = {}
    for r in dense_results:
        key = r["text"]
        fused[key] = {**r, "fused_score": alpha * r["score"]}
    for r in sparse_results:
        key = r["text"]
        if key in fused:
            fused[key]["fused_score"] += (1 - alpha) * r["score"]
        else:
            fused[key] = {**r, "fused_score": (1 - alpha) * r["score"]}

    ranked = sorted(fused.values(), key=lambda r: r["fused_score"], reverse=True)[:top_k]
    for r in ranked:
        r["score"] = r.pop("fused_score")
    return ranked
