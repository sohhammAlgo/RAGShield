from typing import Any

from pydantic import BaseModel, Field


class CacheConfigOut(BaseModel):
    enabled: bool
    similarity_threshold: float
    max_entries: int


class CacheConfigUpdate(BaseModel):
    enabled: bool | None = None
    similarity_threshold: float | None = Field(default=None, ge=0.5, le=1.0)
    max_entries: int | None = Field(default=None, ge=1, le=5000)


class CacheEntryOut(BaseModel):
    id: str
    knowledge_base_id: str
    question: str
    answer_preview: str
    model: str
    prompt_version: str
    top_k: int
    hits: int
    created_at: str


class CacheClearIn(BaseModel):
    knowledge_base_id: str | None = None


class CacheClearOut(BaseModel):
    removed: int


class CacheStatsOut(BaseModel):
    config: CacheConfigOut
    entries: int
    queries_recorded: int
    since: str | None
    lookups: int
    hits: int
    misses: int
    bypassed: int
    hit_rate: float | None
    latency: dict[str, Any]
