from app.core.config import settings
from app.services.vectorstore import FAISSStore
from app.services.vectorstore_pinecone import PineconeStore


def get_vector_store():
    provider = (settings.VECTOR_PROVIDER or "faiss").lower()
    if provider == "pinecone":
        print("CHOSEN")
        return PineconeStore()
    return FAISSStore()