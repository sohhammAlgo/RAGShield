from typing import Any

from pydantic import BaseModel


class MetricsOut(BaseModel):
    generated_at: str
    usage: dict[str, Any]
    cache: dict[str, Any]
    latency: dict[str, Any]
    tokens: dict[str, Any]
    evaluation: dict[str, Any]
    security: dict[str, Any]
    notes: list[str]
