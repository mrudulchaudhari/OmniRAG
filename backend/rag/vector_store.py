"""
Lightweight local vector store built on FAISS, with a parallel metadata
list persisted as JSON. No external DB / service required.
"""
import json
import threading
from pathlib import Path
from typing import List, Dict, Optional
import numpy as np
import faiss
from backend.config import settings


class VectorStore:
    def __init__(self):
        self._lock = threading.Lock()
        self.index_path = settings.INDEX_DIR / "faiss.index"
        self.meta_path = settings.INDEX_DIR / "meta.json"
        self.dim = settings.EMBEDDING_DIM
        self.index = faiss.IndexFlatIP(self.dim)  # cosine sim via normalized vectors
        self.metadata: List[Dict] = []  # parallel list: {text, source, source_type}
        self._load()

    def _load(self):
        # Both files must exist AND be non-empty/valid, otherwise start fresh
        # rather than crashing on boot (e.g. leftover placeholder/empty files,
        # or a previous run that was killed mid-write).
        if not self.index_path.exists() or not self.meta_path.exists():
            return

        try:
            if self.meta_path.stat().st_size == 0:
                raise ValueError("meta.json is empty")
            metadata = json.loads(self.meta_path.read_text())
            index = faiss.read_index(str(self.index_path))
        except Exception as e:
            print(f"[vector_store] Ignoring corrupt/incompatible index on disk ({e}); starting fresh.")
            self.index = faiss.IndexFlatIP(self.dim)
            self.metadata = []
            return

        self.index = index
        self.metadata = metadata

    def _persist(self):
        faiss.write_index(self.index, str(self.index_path))
        self.meta_path.write_text(json.dumps(self.metadata, ensure_ascii=False))

    def add(self, embeddings: np.ndarray, chunks: List[str], source: str, source_type: str):
        with self._lock:
            self.index.add(embeddings)
            for c in chunks:
                self.metadata.append({"text": c, "source": source, "source_type": source_type})
            self._persist()

    def search(self, query_vec: np.ndarray, top_k: int = 5, source_filter: Optional[str] = None):
        with self._lock:
            if self.index.ntotal == 0:
                return []
            # over-fetch a bit when filtering by source type
            fetch_k = top_k * 5 if source_filter else top_k
            fetch_k = min(fetch_k, self.index.ntotal)
            scores, idxs = self.index.search(np.array([query_vec]), fetch_k)

        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            meta = self.metadata[idx]
            if source_filter and meta["source_type"] != source_filter:
                continue
            results.append({**meta, "score": float(score)})
            if len(results) >= top_k:
                break
        return results

    def all_texts(self) -> List[str]:
        return [m["text"] for m in self.metadata]

    def stats(self) -> Dict:
        by_source = {}
        for m in self.metadata:
            key = (m["source"], m["source_type"])
            by_source[key] = by_source.get(key, 0) + 1
        return {
            "total_chunks": len(self.metadata),
            "documents": [
                {"source": s, "source_type": t, "chunk_count": c}
                for (s, t), c in by_source.items()
            ],
        }

    def clear(self):
        with self._lock:
            self.index = faiss.IndexFlatIP(self.dim)
            self.metadata = []
            self._persist()


# Singleton instance used across the app
vector_store = VectorStore()