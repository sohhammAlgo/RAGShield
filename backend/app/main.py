import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.deps import build_container
from app.api.routes import cache, evaluations, health, knowledge_bases, metrics, query, security
from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.core.logging import setup_logging
from app.core.middleware import BodySizeLimitMiddleware, SecurityHeadersMiddleware
from app.ml.embeddings import Embedder, SentenceTransformerEmbedder
from app.ml.llm_client import OllamaClient

log = logging.getLogger("ragshield")


def create_app(settings: Settings | None = None, embedder: Embedder | None = None,
               llm: OllamaClient | None = None, judge: OllamaClient | None = None) -> FastAPI:
    settings = settings or get_settings()
    setup_logging()
    app = FastAPI(title="RAGShield API", version="0.1.0",telemetry={"logs": False},
                  description="RAG reliability, evaluation & security platform (Phases 1-6: RAG core, evaluation, security testing, semantic cache, metrics + exports).")
    app.state.container = build_container(
        settings,
        embedder or SentenceTransformerEmbedder(settings.embedding_model),
        llm or OllamaClient(settings.ollama_base_url, settings.ollama_model, settings.ollama_timeout_s),
        judge or OllamaClient(settings.ollama_base_url, settings.judge_model, settings.ollama_timeout_s),
    )
    # Order matters: the last middleware added is outermost, so CORS headers also appear on 413 responses.
    app.add_middleware(BodySizeLimitMiddleware, upload_limit=settings.max_upload_bytes, json_limit=settings.max_json_bytes)
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST", "PATCH", "DELETE"],
                       allow_headers=["Content-Type"])

    @app.exception_handler(AppError)
    async def _app_error(_: Request, exc: AppError):
        return JSONResponse(status_code=exc.status_code, content={"error": {"code": exc.code, "message": exc.message}})

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError):
        detail = [{"field": ".".join(str(p) for p in e["loc"][1:]), "message": e["msg"]} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"error": {"code": "validation_error",
                                                                "message": "Invalid request.", "details": detail}})

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception):
        log.exception("unhandled error")  # stack trace stays in logs, never in the response
        return JSONResponse(status_code=500, content={"error": {"code": "internal_error",
                                                                "message": "Internal server error."}})

    for r in (health.router, knowledge_bases.router, query.router, evaluations.router, security.router, cache.router, metrics.router):
        app.include_router(r, prefix="/api/v1")
    return app
