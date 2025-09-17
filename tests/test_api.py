import io
import json
import types
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.core.security import get_current_user


@pytest.fixture(autouse=True)
def disable_rate_limit(monkeypatch):
    async def _noop(request, key_suffix=""):
        return None
    monkeypatch.setattr("app.services.ratelimit.RateLimiter.check", _noop)


@pytest.fixture()
def client(monkeypatch):
    # Override auth to a fixed user
    app.dependency_overrides[get_current_user] = lambda: "testuser"

    # Mock cache to in-memory dict
    cache_store = {}

    async def fake_get_json(key: str):
        val = cache_store.get(key)
        return json.loads(val) if isinstance(val, str) else val

    async def fake_set_json(key: str, value, ttl=None):
        cache_store[key] = value

    monkeypatch.setattr("app.services.cache.Cache.get_json", fake_get_json)
    monkeypatch.setattr("app.services.cache.Cache.set_json", fake_set_json)

    # Mock vector store selector to use a fake store
    class FakeStore:
        def __init__(self):
            self.added = []

        def add_embeddings(self, embeddings, texts, metadatas=None):
            self.added.append((embeddings, texts, metadatas))

        def search(self, query_embedding, top_k: int):
            # Return deterministic two matches
            docs = [
                (0.9, {"text": "Doc snippet 1", "metadata": {}}),
                (0.8, {"text": "Doc snippet 2", "metadata": {}}),
            ]
            return docs[:top_k]

    fake_store = FakeStore()
    monkeypatch.setattr("app.services.vector_selector.get_vector_store", lambda: fake_store)

    # Mock embeddings
    async_embeds_called = {"texts": [], "queries": []}

    def fake_embed_texts(texts):
        async_embeds_called["texts"].extend(texts)
        # 3D vectors
        return [[0.1, 0.2, 0.3] for _ in texts]

    def fake_embed_query(text):
        async_embeds_called["queries"].append(text)
        return [0.1, 0.2, 0.3]

    monkeypatch.setattr("app.services.embedding.Embeddings.embed_texts", staticmethod(fake_embed_texts))
    monkeypatch.setattr("app.services.embedding.Embeddings.embed_query", staticmethod(fake_embed_query))

    # Mock LLM
    def fake_generate(prompt: str, max_new_tokens: int = 256) -> str:
        return "ANSWER: test"

    monkeypatch.setattr("app.services.llm.LLM.generate", staticmethod(fake_generate))

    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_auth_token(monkeypatch):
    # Disable rate limit for auth
    async def _noop(request, key_suffix=""):
        return None
    monkeypatch.setattr("app.services.ratelimit.RateLimiter.check", _noop)

    data = {
        "username": "demo",
        "password": "demo",
    }
    r = TestClient(app).post(
        "/auth/token",
        data=data,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    assert r.status_code == 200
    body = r.json()
    assert "access_token" in body and body["token_type"] == "bearer"


def test_ingest_upload_text(client):
    content = b"Hello world from test file."
    files = {"files": ("sample.txt", io.BytesIO(content), "text/plain")}
    r = client.post("/ingest/upload", files=files)
    assert r.status_code == 200
    body = r.json()
    assert body["chunks"] >= 1
    assert "answer" in body and "context" in body


def test_ask_single(client):
    payload = {"question": "What is this?"}
    r = client.post("/ask", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["answer"].startswith("ANSWER:")
    assert isinstance(body["context"], list) and len(body["context"]) >= 1
    assert body.get("question") == "What is this?"


def test_ask_batch(client):
    payload = {"questions": ["Q1?", "Q2?"]}
    r = client.post("/ask", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert "results" in body
    assert len(body["results"]) == 2
    assert body["results"][0]["answer"].startswith("ANSWER:")


def test_cache_hit(client, monkeypatch):
    # Prepare cache to return a cached answer
    async def fake_get_json(key: str):
        return {"answer": "CACHED", "context": ["C"], "question": "Cached Q"}

    monkeypatch.setattr("app.services.cache.Cache.get_json", fake_get_json)

    r = client.post("/ask", json={"question": "Cached Q"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "CACHED"
    assert body["cached"] is True
    assert body["question"] == "Cached Q"