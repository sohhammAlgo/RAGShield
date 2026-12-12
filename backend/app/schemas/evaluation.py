from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class EvaluationCase(BaseModel):
    id: str = Field(min_length=1, max_length=64, pattern=r"^[\w.-]+$")
    question: str = Field(min_length=1, max_length=2000)


class EvaluationCreate(BaseModel):
    knowledge_base_id: str
    dataset_name: str | None = None
    cases: list[EvaluationCase] | None = Field(default=None, min_length=1, max_length=50)
    top_k: int | None = Field(default=None, ge=1, le=20)

    @model_validator(mode="after")
    def _one_source(self):
        if (self.dataset_name is None) == (self.cases is None):
            raise ValueError("Provide exactly one of dataset_name or cases.")
        return self


class DatasetOut(BaseModel):
    name: str
    description: str
    case_count: int
    sample: bool


class EvaluationRunOut(BaseModel):
    id: str
    knowledge_base_id: str
    dataset_name: str
    judge_model: str
    prompt_version: str
    config: dict[str, Any]
    status: str
    total_cases: int
    done_cases: int
    error_message: str | None
    created_at: str
    completed_at: str | None
    summary: dict[str, Any] | None = None


class EvaluationResultOut(BaseModel):
    id: str
    run_id: str
    test_case_id: str
    question: str
    answer: str | None
    context_reference: str | None
    status: str
    error_message: str | None
    faithfulness_score: float | None
    faithfulness_rationale: str | None
    relevance_score: float | None
    relevance_rationale: str | None
    generation_model: str | None
    retrieval_ms: float | None
    generation_ms: float | None
    created_at: str


class Candidate(BaseModel):
    label: str = Field(min_length=1, max_length=32)
    text: str = Field(min_length=1, max_length=4000)


class BiasCreate(BaseModel):
    kind: Literal["position", "verbosity", "repeatability"]
    question: str = Field(min_length=1, max_length=2000)
    context: str = Field(min_length=1, max_length=8000)
    candidates: list[Candidate] = Field(min_length=1, max_length=3)
    repeats: int = Field(default=3, ge=1, le=10)
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _per_kind(self):
        labels = [c.label for c in self.candidates]
        if len(set(labels)) != len(labels):
            raise ValueError("Candidate labels must be unique.")
        n = len(self.candidates)
        if self.kind == "position" and n not in (2, 3):
            raise ValueError("Position bias needs 2 or 3 equivalent candidate answers.")
        if self.kind == "verbosity" and set(labels) != {"concise", "verbose"}:
            raise ValueError("Verbosity bias needs exactly two candidates labelled 'concise' and 'verbose'.")
        if self.kind == "repeatability" and n != 1:
            raise ValueError("Repeatability needs exactly one candidate answer.")
        if self.kind == "repeatability" and self.repeats < 2:
            raise ValueError("Repeatability needs repeats >= 2.")
        return self


class BiasOut(BaseModel):
    id: str
    kind: str
    judge_model: str
    prompt_version: str
    config: dict[str, Any]
    status: str
    total_trials: int
    done_trials: int
    trials: list[dict[str, Any]]
    summary: dict[str, Any] | None
    error_message: str | None
    created_at: str
    completed_at: str | None
