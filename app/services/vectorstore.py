import os
import json
from typing import List, Tuple

import faiss
import numpy as np

from app.core.config import settings


class FAISSStore:
    def __init__(self, index_path: str | None = None):
        self.index_path = index_path or settings.INDEX_PATH
        self.meta_path = f"{self.index_path}.meta.json"
        self.dim: int | None = None
        self.index: faiss.IndexFlatIP | None = None
        self.docs: list[dict] = []  # [{"text": str, "metadata": {}}]

        self._load()

    def _load(self):
        if os.path.exists(self.index_path) and os.path.exists(self.meta_path):
            self.index = faiss.read_index(self.index_path)
            with open(self.meta_path, "r") as f:
                meta = json.load(f)
            self.dim = meta["dim"]
            self.docs = meta["docs"]
        else:
            os.makedirs(os.path.dirname(self.index_path), exist_ok=True)

    def _save(self):
        assert self.index is not None and self.dim is not None
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "w") as f:
            json.dump({"dim": self.dim, "docs": self.docs}, f)

    def _ensure_index(self, dim: int):
        if self.index is None:
            self.dim = dim
            self.index = faiss.IndexFlatIP(dim)  # cosine similarity with normalized vectors

    def add_embeddings(self, embeddings: List[List[float]], texts: List[str], metadatas: List[dict] | None = None):
        vectors = np.array(embeddings, dtype=np.float32)
        if self.dim is None:
            self._ensure_index(vectors.shape[1])
        if vectors.shape[1] != self.dim:
            raise ValueError("Embedding dimension mismatch")
        self.index.add(vectors)
        for i, text in enumerate(texts):
            md = (metadatas[i] if metadatas else {}) or {}
            self.docs.append({"text": text, "metadata": md})
        self._save()

    def search(self, query_embedding: List[float], top_k: int) -> List[Tuple[float, dict]]:
        if self.index is None:
            return []
        q = np.array([query_embedding], dtype=np.float32)
        scores, idxs = self.index.search(q, top_k)
        results: List[Tuple[float, dict]] = []
        for score, idx in zip(scores[0].tolist(), idxs[0].tolist()):
            if idx == -1:
                continue
            doc = self.docs[idx]
            results.append((float(score), doc))
        return results