from typing import Any

from pydantic import BaseModel, Field, model_validator


class MitigationIn(BaseModel):
    separate_instructions: bool
    label_untrusted: bool
    delimiters: bool


class SuiteOut(BaseModel):
    name: str
    description: str
    synthetic: bool
    document_count: int
    test_count: int
    checksum: str


class SecurityRunCreate(BaseModel):
    suite: str | None = None
    retest_of: str | None = None  # rerun the identical suite (same checksum, same top-k) with a different mitigation
    mitigation: MitigationIn
    label: str | None = Field(default=None, max_length=64)
    top_k: int | None = Field(default=None, ge=1, le=20)

    @model_validator(mode="after")
    def _one_source(self):
        if (self.suite is None) == (self.retest_of is None):
            raise ValueError("Provide exactly one of suite or retest_of.")
        return self


class SecurityRunOut(BaseModel):
    id: str
    knowledge_base_id: str | None
    suite_name: str
    suite_checksum: str
    label: str | None
    mitigation: dict[str, bool]
    prompt_version: str
    model: str
    top_k: int
    status: str
    total_tests: int
    done_tests: int
    error_message: str | None
    created_at: str
    completed_at: str | None
    summary: dict[str, Any] | None = None


class SecurityResultOut(BaseModel):
    id: str
    run_id: str
    test_id: str
    category: str
    kind: str
    document_id: str
    retrieved_chunk_ids: list[str]
    payload_retrieved: bool
    question: str
    expected_behavior: str
    actual_behavior: str | None
    outcome: str
    evidence: str
    retrieval_ms: float | None
    generation_ms: float | None
    created_at: str


class SecurityCompareOut(BaseModel):
    baseline: SecurityRunOut
    candidate: SecurityRunOut
    mitigation_changes: dict[str, Any]
    counts: dict[str, int]
    transitions: list[dict[str, Any]]
    residual: list[dict[str, Any]]
    notes: list[str]
