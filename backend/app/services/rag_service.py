"""RAG pipeline: embed question -> semantic cache lookup -> retrieve -> build prompt -> generate -> real sources + timing.
Every successful query is recorded in query_log (the source of all cache/latency metrics)."""
import logging
import time
import uuid

from app.cache.semantic_cache import Scope, SemanticCache
from app.core.config import Settings
from app.db.session import Database
from app.ml.embeddings import Embedder
from app.ml.llm_client import OllamaClient
from app.ml.prompt_builder import MitigationConfig, build_messages
from app.retrieval.vector_store import VectorStore
from app.services.knowledge_base_service import KnowledgeBaseService, now

log = logging.getLogger(__name__)
NO_CONTEXT_ANSWER = "No documents have been indexed in this knowledge base yet, so there is nothing to answer from."
ACCESS_CONTEXT = "default"  # single-user, no auth yet


class RagService:
    def __init__(self, kbs: KnowledgeBaseService, store: VectorStore, embedder: Embedder, llm: OllamaClient,
                 settings: Settings, cache: SemanticCache, db: Database):
        self.kbs, self.store, self.embedder, self.llm, self.settings, self.cache, self.db = kbs, store, embedder, llm, settings, cache, db

    def query(self, kb_id: str, question: str, top_k: int | None = None, include_context: bool = False,
              mitigation: MitigationConfig | None = None, use_cache: bool = True, origin: str = "query") -> dict:
        """use_cache=False (and include_context=True) means: never read from and never write to the cache.
        Evaluation and security runs always pass use_cache=False."""
        t0 = time.perf_counter()
        self.kbs.get(kb_id)  # 404 if missing
        cfg, k = mitigation or MitigationConfig(), top_k or self.settings.top_k
        vector = self.embedder.embed([question])[0]
        t_emb = time.perf_counter()
        enabled = self.cache.config.enabled
        cacheable = enabled and use_cache and not include_context
        cache = {"enabled": enabled, "hit": False, "bypassed": enabled and not cacheable, "similarity": None,
                 "lookup_ms": 0.0, "matched_question": None, "entry_age_s": None}
        scope = Scope(kb_id, self.llm.model, cfg.version, k, self.embedder.model_id, ACCESS_CONTEXT)
        if cacheable:
            hit = self.cache.lookup(scope, vector)
            t_look = time.perf_counter()
            cache.update(lookup_ms=round((t_look - t_emb) * 1000, 3), similarity=hit.similarity)
            if hit.hit and hit.entry:
                p = hit.entry.payload
                cache.update(hit=True, matched_question=hit.entry.question, entry_age_s=round(time.time() - hit.entry.created_at, 1))
                total = (t_look - t0) * 1000
                out = {"answer": p["answer"], "sources": p["sources"], "model": p["model"], "answer_source": "cached",
                       "prompt_version": p["prompt_version"], "prompt_tokens": None, "completion_tokens": None, "cache": cache,
                       "timing_ms": {"retrieval": round((t_emb - t0) * 1000, 2), "generation": 0.0,
                                     "cache_lookup": cache["lookup_ms"], "total": round(total, 2)}}
                self._log(out, origin, kb_id, question, checked=True)
                return out
        t_look = time.perf_counter()
        chunks = self.store.query(kb_id, self.embedder.model_id, vector, k)
        t1 = time.perf_counter()
        sources = [{"document_id": c.document_id, "filename": c.filename, "chunk_id": c.chunk_id, "chunk_index": c.chunk_index,
                    "page": c.page, "excerpt": c.text[:300], "score": c.score} for c in chunks]
        retrieval_ms = round((t_emb - t0) * 1000 + (t1 - t_look) * 1000, 2)
        if not chunks:
            out = {"answer": NO_CONTEXT_ANSWER, "sources": [], "model": None, "answer_source": "no_context", "prompt_version": cfg.version,
                   "prompt_tokens": None, "completion_tokens": None, "cache": cache,
                   "timing_ms": {"retrieval": retrieval_ms, "generation": 0.0, "cache_lookup": cache["lookup_ms"], "total": round((t1 - t0) * 1000, 2)}}
        else:
            result = self.llm.chat(build_messages(question, chunks, cfg))
            t2 = time.perf_counter()
            out = {"answer": result.text, "sources": sources, "model": result.model, "answer_source": "generated", "prompt_version": cfg.version,
                   "prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens, "cache": cache,
                   "timing_ms": {"retrieval": retrieval_ms, "generation": round((t2 - t1) * 1000, 2), "cache_lookup": cache["lookup_ms"],
                                 "total": round((t2 - t0) * 1000, 2)}}
            if cacheable:  # only real generated answers are cached; never no-context results or failures
                self.cache.store(scope, question, vector, {"answer": out["answer"], "sources": sources, "model": result.model,
                                                           "prompt_version": cfg.version})
        if include_context:
            out["context"] = [{"chunk_id": c.chunk_id, "document_id": c.document_id, "filename": c.filename, "page": c.page, "text": c.text}
                              for c in chunks]
        self._log(out, origin, kb_id, question, checked=cacheable)
        return out

    def _log(self, out: dict, origin: str, kb_id: str, question: str, checked: bool) -> None:
        t, c = out["timing_ms"], out["cache"]
        try:
            with self.db.connect() as conn:
                conn.execute("INSERT INTO query_log (id,created_at,origin,knowledge_base_id,answer_source,cache_checked,cache_hit,"
                             "cache_bypassed,similarity,cache_lookup_ms,retrieval_ms,generation_ms,total_ms,model,prompt_version,"
                             "prompt_tokens,completion_tokens,question_chars) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                             (uuid.uuid4().hex, now(), origin, kb_id, out["answer_source"], int(checked), int(c["hit"]), int(c["bypassed"]),
                              c["similarity"], t["cache_lookup"], t["retrieval"], t["generation"], t["total"], out["model"],
                              out["prompt_version"], out["prompt_tokens"], out["completion_tokens"], len(question)))
        except Exception:  # metrics must never break an answer
            log.exception("could not record query_log row")
