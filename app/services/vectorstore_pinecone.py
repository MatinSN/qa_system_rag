from typing import List, Tuple
import os
from pinecone import Pinecone, ServerlessSpec
from app.core.config import settings

class PineconeStore:
    def __init__(self):
        if not settings.PINECONE_API_KEY:
            raise RuntimeError("PINECONE_API_KEY not configured")
        print("HERE?")
        self.pc = Pinecone(api_key=settings.PINECONE_API_KEY)
        print("YESS?")
        spec = ServerlessSpec(cloud="aws", region=settings.PINECONE_ENV or "us-east-1")
        # Create index if not exists
        idx_name = settings.PINECONE_INDEX
        if idx_name not in [i.name for i in self.pc.list_indexes()]:
            self.pc.create_index(name=idx_name, dimension=settings.PINECONE_DIM, metric="cosine", spec=spec)
        self.index = self.pc.Index(idx_name)

    def add_embeddings(self, embeddings: List[List[float]], texts: List[str], metadatas: List[dict] | None = None):
        vectors = []
        for i, vec in enumerate(embeddings):
            md = (metadatas[i] if metadatas else {}) or {}
            vectors.append({
                "id": f"doc-{len(texts)}-{i}",
                "values": vec,
                "metadata": {"text": texts[i], **md}
            })
        self.index.upsert(vectors=vectors)

    def search(self, query_embedding: List[float], top_k: int):
        res = self.index.query(vector=query_embedding, top_k=top_k, include_metadata=True)
        results: List[Tuple[float, dict]] = []
        for match in res.matches or []:
            results.append((float(match.score), {"text": match.metadata.get("text", ""), "metadata": match.metadata}))
        return results