from typing import List
from app.core.config import settings

# Local HF embedding (optional fallback)
try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None  # type: ignore

from app.services.embedding_gemini import GeminiEmbeddings
from app.services.embedding_hf_api import HFAPIEmbeddings


class Embeddings:
    _model = None

    @classmethod
    def _embed_hf_local(cls, texts: List[str]) -> List[List[float]]:
        if SentenceTransformer is None:
            raise RuntimeError("sentence-transformers not available")
        if cls._model is None:
            cls._model = SentenceTransformer(settings.EMBEDDING_MODEL)
        vectors = cls._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return vectors.tolist()

    @classmethod
    def embed_texts(cls, texts: List[str]) -> List[List[float]]:
        provider = (settings.EMBEDDING_PROVIDER or "hf_api").lower()
        if provider == "gemini":
            return GeminiEmbeddings.embed_texts(texts)
        if provider in ("hf_api", "hf-online", "hf_inference"):
            print("HERE we are")
            return HFAPIEmbeddings.embed_texts(texts)
        # default to local HF if explicitly set
        return cls._embed_hf_local(texts)

    @classmethod
    def embed_query(cls, text: str) -> List[float]:
        return cls.embed_texts([text])[0]