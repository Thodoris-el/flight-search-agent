from contextlib import asynccontextmanager
import logging
from time import perf_counter

from fastapi import FastAPI

from api.policy_routes import router as policy_router
from api.routes import router
from scripts.db import close_pool, init_pool
from scripts.observability import event


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_pool()
    try:
        yield
    finally:
        close_pool()


app = FastAPI(
    title="Flight Search API",
    version="0.1.0",
    description="Exact flight search, BM25/HNSW destination search with RRF, and airline policy RAG.",
    lifespan=lifespan,
)
app.include_router(router)
app.include_router(policy_router)


@app.get("/health", tags=["Health"], operation_id="health_check")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.middleware("http")
async def log_requests(request, call_next):
    started = perf_counter()
    log_request = request.url.path != "/health"
    if log_request:
        event("http.request", method=request.method, path=request.url.path)
    try:
        response = await call_next(request)
    except Exception as error:
        event("http.error", level=logging.ERROR, path=request.url.path,
              error_type=type(error).__name__, elapsed_ms=round((perf_counter() - started) * 1000, 2))
        raise
    if log_request:
        event("http.response", path=request.url.path, status=response.status_code,
              elapsed_ms=round((perf_counter() - started) * 1000, 2))
    return response
