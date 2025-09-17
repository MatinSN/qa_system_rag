from typing import List
import google.generativeai as genai
from app.core.config import settings

class GeminiLLM:
    _inited = False

    @classmethod
    def _ensure_init(cls):
        if not cls._inited:
            if not settings.GEMINI_API_KEY:
                raise RuntimeError("GEMINI_API_KEY not configured")
            genai.configure(api_key=settings.GEMINI_API_KEY)
            cls._inited = True

    @classmethod
    def generate(cls, prompt: str, max_tokens: int = 512) -> str:
        cls._ensure_init()
        model = genai.GenerativeModel(settings.GEMINI_GEN_MODEL)
        resp = model.generate_content(prompt, generation_config={"max_output_tokens": max_tokens})
        return (resp.text or "").strip()