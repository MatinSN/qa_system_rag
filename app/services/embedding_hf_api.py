from __future__ import annotations

import os
from typing import List
import requests

from app.core.config import settings


class HFAPIEmbeddings:
    """
    Hugging Face Inference API embeddings client.
    Uses sentence-transformers models that expose a /embeddings task.
    """

    _session = requests.Session()

    @staticmethod
    def _headers() -> dict:
        token = settings.HUGGINGFACE_API_TOKEN or os.getenv("HUGGINGFACE_API_TOKEN")
        if not token:
            raise RuntimeError("HUGGINGFACE_API_TOKEN is not set")
        return {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }

    @staticmethod
    def _endpoint(model: str) -> str:
        # Inference API embeddings endpoint
        return f"https://router.huggingface.co/hf-inference/models/intfloat/multilingual-e5-large/pipeline/feature-extraction"

    @classmethod
    def embed_texts(cls, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        url = cls._endpoint(settings.EMBEDDING_MODEL)
        # According to HF, send a list of strings for batch feature extraction
        payload = {
            "inputs": texts,
            "options": {"wait_for_model": True}
        }
        resp = cls._session.post(url, headers=cls._headers(), json=payload, timeout=60)
        if resp.status_code >= 400:
            raise RuntimeError(f"HF Inference API error {resp.status_code}: {resp.text}")
        data = resp.json()
        
        # data is typically a list of vectors (one per input)
        if not isinstance(data, list) or not isinstance(data[0], list):
            # Some models may return nested shapes; normalize to list[list[float]]
            # If single input returns a single vector, wrap it.
            if isinstance(data, list):
                return [data] if data and isinstance(data[0], (int, float)) else []
            return []
        return data

    @classmethod
    def embed_query(cls, text: str) -> List[float]:
        vectors = cls.embed_texts([text])
        return vectors[0] if vectors else []