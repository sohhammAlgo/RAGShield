from dataclasses import dataclass

from fastapi import Request

from app.cache.semantic_cache import SemanticCache
from app.core.config import Settings
from app.db.session import Database
from app.ml.embeddings import Embedder
from app.ml.llm_client import OllamaClient
from app.retrieval.vector_store import VectorStore
from app.services.cache_service import CacheService
from app.services.evaluation_service import EvaluationService
from app.services.ingestion_service import IngestionService
from app.services.knowledge_base_service import KnowledgeBaseService
from app.services.metrics_service import MetricsService
from app.services.report_service import ReportService
from app.services.security_service import SecurityService
from app.services.rag_service import RagService


@dataclass
class Container:
    settings: Settings
    db: Database
    store: VectorStore
    embedder: Embedder
    llm: OllamaClient
    kbs: KnowledgeBaseService
    ingestion: IngestionService
    rag: RagService
    judge: OllamaClient
    evaluation: EvaluationService
    security: SecurityService
    cache: SemanticCache
    cache_service: CacheService
    metrics: MetricsService
    reports: ReportService


def build_container(settings: Settings, embedder: Embedder, llm: OllamaClient, judge: OllamaClient) -> Container:
    settings.ensure_dirs()
    db, store = Database(settings.sqlite_path), VectorStore(settings.chroma_dir)
    cache = SemanticCache()
    cache_service = CacheService(db, cache, settings)
    kbs = KnowledgeBaseService(db, store, settings, embedder.model_id, cache)
    rag = RagService(kbs, store, embedder, llm, settings, cache, db)
    ingestion = IngestionService(db, store, embedder, kbs, settings)
    evaluation = EvaluationService(db, kbs, rag, judge, settings)
    security = SecurityService(db, kbs, ingestion, rag, settings)
    metrics = MetricsService(db, evaluation, security, cache_service, settings)
    return Container(settings, db, store, embedder, llm, kbs,
                     ingestion, rag, judge,
                     evaluation, security, cache, cache_service, metrics, ReportService(evaluation, security, metrics))


def get_container(request: Request) -> Container:
    return request.app.state.container
