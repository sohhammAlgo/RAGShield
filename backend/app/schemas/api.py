from typing import Literal

from pydantic import BaseModel, Field


class KnowledgeBaseCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    description: str | None = Field(default=None, max_length=500)
    chunk_size: int | None = Field(default=None, ge=100, le=4000)
    chunk_overlap: int | None = Field(default=None, ge=0, le=1000)


class KnowledgeBaseOut(BaseModel):
    id: str
    name: str
    description: str | None
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    document_count: int = 0
    created_at: str
    updated_at: str


class DocumentOut(BaseModel):
    id: str
    knowledge_base_id: str
    filename: str
    content_type: str
    file_size: int
    status: str
    error_message: str | None
    chunk_count: int
    created_at: str


class QueryRequest(BaseModel):
    knowledge_base_id: str
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    bypass_cache: bool = False


class Source(BaseModel):
    document_id: str
    filename: str
    chunk_id: str
    chunk_index: int
    page: int | None
    excerpt: str
    score: float


class Timing(BaseModel):
    retrieval: float
    generation: float
    total: float
    cache_lookup: float = 0.0


class CacheInfo(BaseModel):
    enabled: bool
    hit: bool
    bypassed: bool
    similarity: float | None = None  # nearest in-scope similarity (also reported on a miss)
    lookup_ms: float = 0.0
    matched_question: str | None = None
    entry_age_s: float | None = None


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]
    timing_ms: Timing
    model: str | None
    prompt_version: str
    answer_source: Literal["generated", "cached", "no_context"]
    cache: "CacheInfo"
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
