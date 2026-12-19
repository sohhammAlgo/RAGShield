"""Cache configuration (persisted), cache metrics (computed from the persisted query log) and admin actions."""
import json
from dataclasses import asdict
from datetime import UTC, datetime

from app.cache.semantic_cache import CacheConfig, SemanticCache
from app.core.config import Settings
from app.db.session import Database
from app.services.knowledge_base_service import now


class CacheService:
    KEY = "cache_config"

    def __init__(self, db: Database, cache: SemanticCache, settings: Settings):
        self.db, self.cache = db, cache
        with db.connect() as c:
            row = c.execute("SELECT value FROM settings_kv WHERE key=?", (self.KEY,)).fetchone()
        if row:
            self.cache.set_config(CacheConfig(**json.loads(row["value"])))
        else:  # first start: defaults come from the environment
            self.cache.set_config(CacheConfig(settings.cache_enabled, settings.cache_threshold, settings.cache_max_entries))

    def get_config(self) -> dict:
        return asdict(self.cache.config)

    def update_config(self, **changes) -> dict:
        cfg = CacheConfig(**{**asdict(self.cache.config), **{k: v for k, v in changes.items() if v is not None}})
        self.cache.set_config(cfg)
        with self.db.connect() as c:
            c.execute("INSERT INTO settings_kv (key,value,updated_at) VALUES (?,?,?) ON CONFLICT(key) DO UPDATE SET "
                      "value=excluded.value, updated_at=excluded.updated_at", (self.KEY, json.dumps(asdict(cfg)), now()))
        return asdict(cfg)

    def entries(self, limit: int = 100) -> list[dict]:
        return [{"id": e.id, "knowledge_base_id": e.scope.knowledge_base_id, "question": e.question,
                 "answer_preview": str(e.payload.get("answer", ""))[:160], "model": e.scope.model,
                 "prompt_version": e.scope.prompt_version, "top_k": e.scope.top_k, "hits": e.hits,
                 "created_at": datetime.fromtimestamp(e.created_at, UTC).isoformat(timespec="seconds")}
                for e in self.cache.entries(limit)]

    def clear(self, kb_id: str | None) -> int:
        return self.cache.clear(kb_id)

    def stats(self) -> dict:
        """Everything here is computed from recorded queries; empty data yields None/0 counts, never invented numbers."""
        with self.db.connect() as c:
            r = c.execute("SELECT COUNT(*) n, COALESCE(SUM(cache_checked),0) lookups, COALESCE(SUM(cache_hit),0) hits, "
                          "COALESCE(SUM(cache_bypassed),0) bypassed, MIN(created_at) since FROM query_log").fetchone()
            hit = c.execute("SELECT COUNT(*) n, AVG(total_ms) mean FROM query_log WHERE cache_hit=1").fetchone()
            miss = c.execute("SELECT COUNT(*) n, AVG(total_ms) mean FROM query_log WHERE cache_checked=1 AND cache_hit=0 "
                             "AND answer_source='generated'").fetchone()
        lookups, hits = r["lookups"], r["hits"]
        def lat(x):
            return {"n": x["n"], "mean_ms": round(x["mean"], 2) if x["mean"] is not None else None}
        h, m = lat(hit), lat(miss)
        return {"config": self.get_config(), "entries": len(self.cache), "queries_recorded": r["n"], "since": r["since"],
                "lookups": lookups, "hits": hits, "misses": lookups - hits, "bypassed": r["bypassed"],
                "hit_rate": round(hits / lookups, 4) if lookups else None,
                "latency": {"hit": h, "miss": m,
                            "speedup": round(m["mean_ms"] / h["mean_ms"], 1) if h["mean_ms"] and m["mean_ms"] else None}}
