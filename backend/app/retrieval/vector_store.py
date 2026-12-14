"""ChromaDB wrapper: one cosine collection per knowledge base, tagged with its embedding model."""
import logging
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.core.errors import EmbeddingMismatch
from app.retrieval.chunking import Chunk


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    page: int | None
    text: str
    score: float  # cosine similarity (1 - distance)


log = logging.getLogger(__name__)


def collection_name(kb_id: str) -> str:
    return f"kb_{kb_id.replace('-', '')}"


class VectorStore:
    def __init__(self, path: Path):
        self._client = chromadb.PersistentClient(path=str(path), settings=ChromaSettings(anonymized_telemetry=False))

    def heartbeat(self) -> None:
        self._client.heartbeat()

    def create_collection(self, kb_id: str, embedding_model: str) -> None:
        self._client.get_or_create_collection(
            collection_name(kb_id), metadata={"hnsw:space": "cosine", "embedding_model": embedding_model}
        )

    def _get(self, kb_id: str, embedding_model: str):
        col = self._client.get_collection(collection_name(kb_id))
        stored = (col.metadata or {}).get("embedding_model")
        if stored != embedding_model:  # never mix embedding spaces
            raise EmbeddingMismatch(
                f"Knowledge base was indexed with '{stored}' but '{embedding_model}' is configured. "
                "Re-create the knowledge base to use a different embedding model."
            )
        return col

    def add_chunks(self, kb_id: str, embedding_model: str, document_id: str, filename: str,
                   chunks: list[Chunk], vectors: list[list[float]]) -> None:
        col = self._get(kb_id, embedding_model)
        col.add(
            ids=[f"{document_id}:{c.index}" for c in chunks],
            embeddings=vectors,
            documents=[c.text for c in chunks],
            metadatas=[{"document_id": document_id, "filename": filename, "chunk_index": c.index,
                        "page": c.page if c.page is not None else -1, "embedding_model": embedding_model}
                       for c in chunks],
        )

    def query(self, kb_id: str, embedding_model: str, vector: list[float], top_k: int) -> list[RetrievedChunk]:
        col = self._get(kb_id, embedding_model)
        total = col.count()
        if total == 0:
            return []
        res = col.query(query_embeddings=[vector], n_results=min(top_k, total),
                        include=["documents", "metadatas", "distances"])
        out = []
        for cid, text, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0], strict=True):
            out.append(RetrievedChunk(cid, meta["document_id"], meta["filename"], meta["chunk_index"],
                                      None if meta["page"] < 0 else meta["page"], text, round(1 - dist, 4)))
        return out

    def count(self, kb_id: str) -> int:
        return self._client.get_collection(collection_name(kb_id)).count()

    def delete_document(self, kb_id: str, document_id: str) -> None:
        try:
            self._client.get_collection(collection_name(kb_id)).delete(where={"document_id": document_id})
        except Exception:  # collection already gone
            log.debug("delete_document: collection %s not found", kb_id)

    def delete_collection(self, kb_id: str) -> None:
        try:
            self._client.delete_collection(collection_name(kb_id))
        except Exception:
            log.debug("delete_collection: collection %s not found", kb_id)
