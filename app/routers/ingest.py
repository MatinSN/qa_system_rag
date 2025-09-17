from typing import List
from fastapi import APIRouter, Depends, File, UploadFile, HTTPException, Request

from app.core.security import get_current_user
from app.services.chunker import chunk_text
from app.services.embedding import Embeddings
from app.services.vector_selector import get_vector_store
from app.services.ratelimit import RateLimiter
from app.schemas import AskResponse

router = APIRouter()


class IngestResponse(AskResponse):
    # Reuse schema base; only 'answer' unused here
    chunks: int


@router.post("/upload", response_model=IngestResponse)
async def upload_files(request: Request, files: List[UploadFile] = File(...), user: str = Depends(get_current_user)):
    await RateLimiter.check(request, key_suffix="ingest")

    texts: List[str] = []

    for f in files:
        if f.content_type not in ("text/plain", "text/markdown", "application/pdf"):
            raise HTTPException(status_code=400, detail=f"Unsupported type: {f.content_type}")
        content = await f.read()
        if f.content_type == "application/pdf":
            try:
                import pypdf
                from io import BytesIO
                reader = pypdf.PdfReader(BytesIO(content))
                text = "\n".join(page.extract_text() or "" for page in reader.pages)
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"PDF parse error: {e}")
        else:
            text = content.decode("utf-8", errors="ignore")
        chunks = chunk_text(text)
        texts.extend(chunks)

    if not texts:
        raise HTTPException(status_code=400, detail="No text extracted")

    embeddings = Embeddings.embed_texts(texts)

    print("HERE",embeddings)

    store = get_vector_store()
    metadatas = [{"user": user}] * len(texts)
    store.add_embeddings(embeddings, texts, metadatas)

    return {"chunks": len(texts), "answer": "", "context": []}