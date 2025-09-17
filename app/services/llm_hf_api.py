import requests
from app.core.config import settings


class HuggingFaceLLM:
    _inited = False
    _base_url = "https://router.huggingface.co/v1/chat/completions"

    @classmethod
    def _ensure_init(cls):
        print("HUggg")
        if not cls._inited:
            if not settings.HUGGINGFACE_API_TOKEN:
                raise RuntimeError("HF_API_TOKEN not configured")
            if not settings.HF_MODEL_NAME:
                raise RuntimeError("HF_MODEL_NAME not configured")
            cls._inited = True

    @classmethod
    def generate(cls, prompt: str, max_tokens: int = 512) -> str:
        cls._ensure_init()

        headers = {
            "Authorization": f"Bearer {settings.HUGGINGFACE_API_TOKEN}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": settings.HF_MODEL_NAME,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "max_tokens": max_tokens,
            "stream": False
        }

        resp = requests.post(cls._base_url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()

        # The API follows OpenAI’s response schema
        return data["choices"][0]["message"]["content"].strip()
