import shutil
import uuid
from datetime import UTC, datetime

from app.core.config import Settings
from app.core.errors import NotFound
from app.db.session import Database
from app.cache.semantic_cache import SemanticCache
from app.retrieval.vector_store import VectorStore


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class KnowledgeBaseService:
    def __init__(self, db: Database, store: VectorStore, settings: Settings, embedding_model: str, cache: SemanticCache):
        self.db, self.store, self.settings, self.embedding_model, self.cache = db, store, settings, embedding_model, cache

    def create(self, name: str, description: str | None, chunk_size: int | None, chunk_overlap: int | None) -> dict:
        size = chunk_size or self.settings.chunk_size
        overlap = self.settings.chunk_overlap if chunk_overlap is None else chunk_overlap
        if overlap >= size:
            from app.core.errors import InvalidInput
            raise InvalidInput("chunk_overlap must be smaller than chunk_size.")
        kb_id, ts = str(uuid.uuid4()), now()
        with self.db.connect() as c:
            c.execute("INSERT INTO knowledge_bases VALUES (?,?,?,?,?,?,?,?)",
                      (kb_id, name.strip(), description, self.embedding_model, size, overlap, ts, ts))
        self.store.create_collection(kb_id, self.embedding_model)
        return self.get(kb_id)

    def get(self, kb_id: str) -> dict:
        with self.db.connect() as c:
            row = c.execute("SELECT k.*, (SELECT COUNT(*) FROM documents d WHERE d.knowledge_base_id=k.id) "
                            "AS document_count FROM knowledge_bases k WHERE k.id=?", (kb_id,)).fetchone()
        if not row:
            raise NotFound("Knowledge base not found.")
        return dict(row)

    def list(self) -> list[dict]:
        with self.db.connect() as c:
            rows = c.execute("SELECT k.*, (SELECT COUNT(*) FROM documents d WHERE d.knowledge_base_id=k.id) "
                             "AS document_count FROM knowledge_bases k ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]

    def delete(self, kb_id: str) -> None:
        self.get(kb_id)
        self.cache.invalidate_kb(kb_id)
        self.store.delete_collection(kb_id)
        shutil.rmtree(self.settings.uploads_dir / kb_id, ignore_errors=True)
        with self.db.connect() as c:  # documents cascade via foreign key
            c.execute("DELETE FROM knowledge_bases WHERE id=?", (kb_id,))
