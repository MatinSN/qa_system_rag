from typing import List
import google.generativeai as genai
from app.core.config import settings

class GeminiEmbeddings:
    _inited = False

    @classmethod
    def _ensure_init(cls):
        if not cls._inited:
            if not settings.GEMINI_API_KEY:
                raise RuntimeError("GEMINI_API_KEY not configured")
            genai.configure(api_key=settings.GEMINI_API_KEY)
            cls._inited = True

    @classmethod
    def embed_texts(cls, texts: List[str]) -> List[List[float]]:
        cls._ensure_init()
        
        # text-embedding-004 supports batching
        model = settings.GEMINI_EMBED_MODEL
        result = genai.embed_content(model=model, content=texts)

        # google-generativeai returns {'embedding': [...]} for single text; for batch, use embed_content with list
        # The python SDK returns a dict with 'embedding' for single or 'embeddings' for batch
        if isinstance(texts, list) and len(texts) > 1:
            embeddings = result["embeddings"]  # list of {'values': [...]}
            return [e.get("values") or e.get("embedding") for e in embeddings]
        else:
            emb = result.get("embedding") or result.get("values")
            return [emb]

    @classmethod
    def embed_query(cls, text: str) -> List[float]:
        return cls.embed_texts([text])[0]