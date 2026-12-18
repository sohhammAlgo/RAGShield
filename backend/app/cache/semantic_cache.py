"""In-process semantic cache. Entries are only ever matched within an identical Scope, so an answer can never be
reused across knowledge bases, models, prompt versions, retrieval configurations or access contexts.
Entries live in memory (lost on restart by design); configuration and metrics are persisted elsewhere."""
import math
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass


@dataclass(frozen=True)
class CacheConfig:
    enabled: bool = True
    similarity_threshold: float = 0.92
    max_entries: int = 500


@dataclass(frozen=True)
class Scope:
    knowledge_base_id: str
    model: str
    prompt_version: str
    top_k: int
    embedding_model: str
    access_context: str = "default"  # no auth yet -> a single context; a future auth layer must supply the real one


@dataclass
class CacheEntry:
    id: str
    scope: Scope
    question: str
    vector: list[float]
    norm: float
    payload: dict
    created_at: float
    hits: int = 0


@dataclass(frozen=True)
class Lookup:
    hit: bool
    similarity: float | None  # nearest in-scope similarity, reported even on a miss (useful for tuning the threshold)
    entry: CacheEntry | None


def _norm(v: list[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


class SemanticCache:
    def __init__(self, config: CacheConfig | None = None):
        self._config = config or CacheConfig()
        self._entries: OrderedDict[str, CacheEntry] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def config(self) -> CacheConfig:
        return self._config

    def set_config(self, config: CacheConfig) -> None:
        with self._lock:
            self._config = config
            self._trim()

    def _trim(self) -> None:
        while len(self._entries) > self._config.max_entries:
            self._entries.popitem(last=False)  # evict least recently used

    def lookup(self, scope: Scope, vector: list[float]) -> Lookup:
        qn = _norm(vector)
        best, best_sim = None, -1.0
        with self._lock:
            for e in self._entries.values():
                if e.scope != scope or qn == 0 or e.norm == 0:
                    continue
                sim = sum(a * b for a, b in zip(vector, e.vector, strict=True)) / (qn * e.norm)
                if sim > best_sim:
                    best, best_sim = e, sim
            if best is None:
                return Lookup(False, None, None)
            shown = math.floor(max(-1.0, min(1.0, best_sim)) * 10000) / 10000  # never display >= threshold on a miss
            if best_sim >= self._config.similarity_threshold:
                best.hits += 1
                self._entries.move_to_end(best.id)
                return Lookup(True, shown, best)
            return Lookup(False, shown, None)

    def store(self, scope: Scope, question: str, vector: list[float], payload: dict) -> None:
        with self._lock:
            n = _norm(vector)
            for e in self._entries.values():  # replace an (almost) identical question instead of duplicating it
                if e.scope == scope and n and e.norm and sum(a * b for a, b in zip(vector, e.vector, strict=True)) / (n * e.norm) >= 0.9999:
                    e.question, e.vector, e.norm, e.payload, e.created_at = question, vector, n, payload, time.time()
                    self._entries.move_to_end(e.id)
                    return
            eid = uuid.uuid4().hex
            self._entries[eid] = CacheEntry(eid, scope, question, vector, n, payload, time.time())
            self._trim()

    def invalidate_kb(self, kb_id: str) -> int:
        return self.clear(kb_id)

    def clear(self, kb_id: str | None = None) -> int:
        with self._lock:
            ids = [i for i, e in self._entries.items() if kb_id is None or e.scope.knowledge_base_id == kb_id]
            for i in ids:
                del self._entries[i]
            return len(ids)

    def entries(self, limit: int = 100) -> list[CacheEntry]:
        with self._lock:
            return list(reversed(self._entries.values()))[:limit]

    def __len__(self) -> int:
        return len(self._entries)
