# Q&A RAG Backend (FastAPI)

## Features
- Document upload (txt/md/pdf) → chunk → embed (SentenceTransformers)
- Store vectors in FAISS (local)
- /ask endpoint with Redis caching
- JWT auth (demo) and rate limiting
- Prometheus metrics at `/metrics`

## Run locally
1. Copy env
```bash
cp .env.example .env
```
2. Start services
```bash
docker compose up --build
```
3. Obtain token
```bash
curl -X POST http://localhost:8000/auth/token -d 'username=demo&password=demo' -H 'Content-Type: application/x-www-form-urlencoded'
```
4. Ingest a text file
```bash
curl -X POST http://localhost:8000/ingest/upload \
  -H "Authorization: Bearer $TOKEN" \
  -F files=@README.md
```
5. Ask a question
```bash
curl -X POST http://localhost:8000/ask \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"question":"What is this project?"}'
```

## Notes
- Replace demo auth with your user system.
- For production, consider Pinecone/Weaviate instead of FAISS.
- Adjust models in `.env`.