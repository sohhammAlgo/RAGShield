"""Centralised, validated configuration (env prefix RAGSHIELD_)."""
from functools import lru_cache
from pathlib import Path

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="RAGSHIELD_", extra="ignore")

    app_env: str = "development"
    host: str = "127.0.0.1"
    port: int = 8000
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.2:3b"
    ollama_judge_model: str | None = None  # defaults to ollama_model
    ollama_timeout_s: float = 120.0
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    data_dir: Path = Path("../data")
    max_upload_bytes: int = 10 * 1024 * 1024
    max_json_bytes: int = 1_000_000
    max_pdf_pages: int = 500
    max_extracted_chars: int = 2_000_000
    chunk_size: int = 800
    chunk_overlap: int = 100
    top_k: int = 4
    pricing_input_per_1k: float | None = None   # optional REFERENCE price (e.g. a hosted API) for hypothetical cost comparison
    pricing_output_per_1k: float | None = None
    pricing_currency: str = "USD"
    cache_enabled: bool = True
    cache_threshold: float = 0.92
    cache_max_entries: int = 500
    cors_origins: list[str] = ["http://localhost:5173"]

    @model_validator(mode="after")
    def _validate(self) -> "Settings":
        if min(self.max_json_bytes, self.max_pdf_pages, self.max_extracted_chars, self.max_upload_bytes) < 1:
            raise ValueError("size limits must be positive")
        if self.chunk_size < 100:
            raise ValueError("chunk_size must be >= 100")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        if not 1 <= self.top_k <= 20:
            raise ValueError("top_k must be between 1 and 20")
        if any(v is not None and v < 0 for v in (self.pricing_input_per_1k, self.pricing_output_per_1k)):
            raise ValueError("pricing values must be >= 0")
        if not 0.5 <= self.cache_threshold <= 1.0:
            raise ValueError("cache_threshold must be between 0.5 and 1.0")
        if not 1 <= self.cache_max_entries <= 5000:
            raise ValueError("cache_max_entries must be between 1 and 5000")
        if "*" in self.cors_origins:
            raise ValueError("CORS origins must be explicit; '*' is not allowed")
        return self

    @property
    def judge_model(self) -> str:
        return self.ollama_judge_model or self.ollama_model

    @property
    def evaluation_dir(self) -> Path:
        return self.data_dir / "evaluation"

    @property
    def security_dir(self) -> Path:
        return self.data_dir / "security-tests"

    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / "ragshield.db"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    def ensure_dirs(self) -> None:
        for p in (self.data_dir, self.uploads_dir, self.chroma_dir):
            p.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
