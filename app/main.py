from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from prometheus_fastapi_instrumentator import Instrumentator

from app.routers import auth, ingest, qa
from app.services.cache import Cache
from app.core.config import settings
from app.middleware import LatencyLoggingMiddleware

app = FastAPI(title=settings.APP_NAME)

# CORS (adjust for frontend origin)
# Note: When allow_credentials=True, you cannot use "*" for allow_origins.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8080",
        "http://127.0.0.1:8080",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request latency logging
app.add_middleware(LatencyLoggingMiddleware)

# Prometheus metrics
Instrumentator().instrument(app).expose(app)

# Routers
app.include_router(auth.router, prefix="/auth", tags=["auth"])
app.include_router(ingest.router, prefix="/ingest", tags=["ingest"])
app.include_router(qa.router, tags=["qa"])

@app.on_event("startup")
async def startup_event():
    # Warm-up Redis connection
    await Cache.get_client()

@app.get("/health")
async def health():
    return {"status": "ok"}