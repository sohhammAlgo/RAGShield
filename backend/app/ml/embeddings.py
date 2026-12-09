"""Embedding interface + Sentence Transformers implementation (loaded lazily)."""
import threading
from typing import Protocol

from app.core.errors import EmbeddingUnavailable


class Embedder(Protocol):
    model_id: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_id: str):
        self.model_id = model_id
        self._model = None
        self._lock = threading.Lock()  # background ingestions may trigger the first load concurrently

    def _load(self):
        with self._lock:
            return self._load_locked()

    def _load_locked(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_id)
            except Exception as exc:  # missing package, offline, bad model id
                raise EmbeddingUnavailable(
                    f"Embedding model '{self.model_id}' could not be loaded ({type(exc).__name__}). "
                    "Install sentence-transformers and make sure the model is downloaded "
                    "(see README: Embedding model setup)."
                ) from None
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self._load().encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vectors]
