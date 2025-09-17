from pydantic import Field
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    APP_NAME: str = "qa-rag-backend"
    APP_ENV: str = "dev"

    SECRET_KEY: str = Field(..., min_length=8)
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60

    REDIS_URL: str = "redis://localhost:6379/0"
    CACHE_TTL_SECONDS: int = 3600

    # Providers
    VECTOR_PROVIDER: str = "faiss"  # faiss | pinecone
    EMBEDDING_PROVIDER: str = "hf_api"  # gemini | hf | hf_api (default hf_api)
    GENERATION_PROVIDER: str = "hf_api"  # gemini | hf (default hf)

    # HF models (used when provider=hf or hf_api)
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    GENERATION_MODEL: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

    # Hugging Face Inference API
    HUGGINGFACE_API_TOKEN: str | None = None
    HF_MODEL_NAME: str = "openai/gpt-oss-120b:cerebras"  # or any other HF model

    # Gemini
    GEMINI_API_KEY: str | None = None
    GEMINI_EMBED_MODEL: str = "models/text-embedding-004"
    GEMINI_GEN_MODEL: str = "models/gemini-1.5-flash"

    # Pinecone
    PINECONE_API_KEY: str | None = None
    PINECONE_ENV: str | None = None
    PINECONE_INDEX: str = "qa-rag-index"
    PINECONE_DIM: int = 1024  # match embedding dim (MiniLM/Gemini-embedding)

    TOP_K: int = 5
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 120

    INDEX_PATH: str = "./data/faiss_index"

    RATE_LIMIT_REQUESTS: int = 60
    RATE_LIMIT_WINDOW_SECONDS: int = 60

    class Config:
        env_file = ".env"

settings = Settings()