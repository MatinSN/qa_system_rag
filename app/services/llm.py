import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from app.core.config import settings
from app.services.llm_gemini import GeminiLLM
from app.services.llm_hf_api import HuggingFaceLLM


class LLM:
    _tokenizer = None
    _model = None

    @classmethod
    def _generate_hf(cls, prompt: str, max_new_tokens: int = 256) -> str:
        if cls._tokenizer is None or cls._model is None:
            cls._tokenizer = AutoTokenizer.from_pretrained(settings.GENERATION_MODEL)
            cls._model = AutoModelForCausalLM.from_pretrained(
                settings.GENERATION_MODEL,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
            )
        inputs = cls._tokenizer(prompt, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.to(cls._model.device) for k, v in inputs.items()}
        output_ids = cls._model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        text = cls._tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return text

    @classmethod
    def generate(cls, prompt: str, max_new_tokens: int = 256) -> str:
        provider = (settings.GENERATION_PROVIDER or "gemini").lower()
        if provider == "gemini":
            return GeminiLLM.generate(prompt, max_tokens=max_new_tokens)
        if provider == "hf_api":
            return HuggingFaceLLM.generate(prompt, max_tokens=max_new_tokens)
        return cls._generate_hf(prompt, max_new_tokens)