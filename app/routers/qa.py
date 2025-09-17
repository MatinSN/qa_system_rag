from typing import List
from fastapi import APIRouter, Depends, HTTPException, Request

from app.core.security import get_current_user
from app.core.config import settings
from app.services.embedding import Embeddings
from app.services.vector_selector import get_vector_store
from app.services.cache import Cache
from app.services.ratelimit import RateLimiter
from app.services.llm import LLM
from app.schemas import AskRequest, AskResponse, BatchAskResponse

router = APIRouter()


@router.post("/ask", response_model=AskResponse | BatchAskResponse)
async def ask(payload: AskRequest, request: Request, user: str = Depends(get_current_user)):
    await RateLimiter.check(request, key_suffix="ask")

    # Support single or batch
    single = payload.question
    batch: List[str] | None = payload.questions

    if not single and not batch:
        raise HTTPException(status_code=400, detail="Provide 'question' or 'questions' (list)")

    store = get_vector_store()

    print("L1")

    async def process_question(q: str):
        cache_key = f"qa:{user}:{q}"
        cached = await Cache.get_json(cache_key)
        if cached:
            return cached | {"cached": True, "question": q}

        q_emb = Embeddings.embed_query(q)
        results = store.search(q_emb, top_k=settings.TOP_K)
        if not results:
            resp = {"answer": "I couldn't find relevant context.", "context": [], "question": q}
            await Cache.set_json(cache_key, resp)
            return resp

        context_blocks = [f"[Snippet {i+1}] {doc['text']}" for i, (_score, doc) in enumerate(results)]
        prompt = (
            "You are a helpful assistant. Use the context snippets to answer the question succinctly.\n"
            "Cite snippets by number when relevant.\n\n"
            + "\n\n".join(context_blocks)
            + f"\n\nQuestion: {q}\nAnswer:"
        )

        answer_text = LLM.generate(prompt)
        response = {
            "answer": answer_text.strip(),
            "context": [doc["text"] for _score, doc in results],
            "question": q,
        }
        await Cache.set_json(cache_key, response)
        return response

    if single:
        return await process_question(single)

    # Batch
    results = []
    for q in batch or []:
        results.append(await process_question(q))
    return {"results": results}