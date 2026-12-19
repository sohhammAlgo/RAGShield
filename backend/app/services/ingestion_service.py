"""Upload -> validate -> store -> (background) extract -> chunk -> embed -> index. Status is persisted at each stage.
register() is fast and synchronous (validation + storing); process() does the slow work and is run as a background task."""
import logging
import uuid
from pathlib import Path

from app.core.config import Settings
from app.core.errors import AppError, Conflict, NotFound
from app.db.session import Database, insert_row, update_row
from app.ml.embeddings import Embedder
from app.retrieval.chunking import chunk_pages
from app.retrieval.extraction import extract_pages
from app.retrieval.vector_store import VectorStore
from app.security.file_validation import validate_upload
from app.services.knowledge_base_service import KnowledgeBaseService, now

log = logging.getLogger(__name__)
EMBED_BATCH = 32
RESTART_MSG = "Indexing was interrupted by a server restart. Delete this document and upload it again."


class IngestionService:
    def __init__(self, db: Database, store: VectorStore, embedder: Embedder, kbs: KnowledgeBaseService, settings: Settings):
        self.db, self.store, self.embedder, self.kbs, self.settings = db, store, embedder, kbs, settings
        self.recover_interrupted()

    def recover_interrupted(self) -> None:
        """Nothing is still indexing after a restart: fail those documents and drop any partial vectors."""
        with self.db.connect() as c:
            stuck = [dict(r) for r in c.execute("SELECT id, knowledge_base_id FROM documents WHERE status IN ('pending','processing')")]
            for d in stuck:
                update_row(c, "documents", d["id"], {"status": "failed", "error_message": RESTART_MSG})
        for d in stuck:
            self.store.delete_document(d["knowledge_base_id"], d["id"])

    def _set(self, doc_id: str, **fields) -> None:
        with self.db.connect() as c:
            update_row(c, "documents", doc_id, fields)

    def _exists(self, doc_id: str) -> bool:
        with self.db.connect() as c:
            return c.execute("SELECT 1 FROM documents WHERE id=?", (doc_id,)).fetchone() is not None

    def register(self, kb_id: str, filename: str, content: bytes) -> dict:
        """Validate, store under a server-generated name and record the document as 'pending'."""
        self.kbs.get(kb_id)  # 404 first: kb_id is only ever used in a filesystem path after it exists in the database
        up = validate_upload(filename, content, self.settings.max_upload_bytes)
        with self.db.connect() as c:
            if c.execute("SELECT 1 FROM documents WHERE knowledge_base_id=? AND checksum=?", (kb_id, up.checksum)).fetchone():
                raise Conflict("An identical document already exists in this knowledge base.")
        directory = self.settings.uploads_dir / kb_id
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / up.stored_name
        path.write_bytes(content)  # never executed; extension and name are server-controlled
        doc_id = str(uuid.uuid4())
        with self.db.connect() as c:
            insert_row(c, "documents", {"id": doc_id, "knowledge_base_id": kb_id, "filename": up.display_name, "stored_path": str(path),
                                        "content_type": up.content_type, "file_size": len(content), "checksum": up.checksum,
                                        "status": "pending", "created_at": now()})
        return self.get(doc_id)

    def process(self, doc_id: str) -> dict | None:
        """Extract, chunk, embed and index one registered document. Never raises: failures are recorded on the document."""
        try:
            doc = self.get(doc_id)
            kb = self.kbs.get(doc["knowledge_base_id"])
        except NotFound:
            return None  # deleted before processing started
        kb_id, path = kb["id"], Path(doc["stored_path"])
        try:
            self._set(doc_id, status="processing")
            pages = extract_pages(path, path.suffix.lower(), self.settings.max_pdf_pages, self.settings.max_extracted_chars)
            chunks = chunk_pages(pages, kb["chunk_size"], kb["chunk_overlap"])
            vectors: list[list[float]] = []
            for i in range(0, len(chunks), EMBED_BATCH):
                vectors += self.embedder.embed([c.text for c in chunks[i:i + EMBED_BATCH]])
            self.store.add_chunks(kb_id, self.embedder.model_id, doc_id, doc["filename"], chunks, vectors)
            if not self._exists(doc_id):  # deleted while indexing: do not leave orphaned vectors behind
                self.store.delete_document(kb_id, doc_id)
                return None
            self._set(doc_id, status="ready", chunk_count=len(chunks))
            self.kbs.cache.invalidate_kb(kb_id)  # new content makes cached answers stale
        except AppError as exc:
            self.store.delete_document(kb_id, doc_id)
            self._set(doc_id, status="failed", error_message=exc.message)
        except Exception:
            log.exception("ingestion failed for document %s", doc_id)  # details stay in logs only
            self.store.delete_document(kb_id, doc_id)
            self._set(doc_id, status="failed", error_message="Unexpected error while processing the document.")
        try:
            return self.get(doc_id)
        except NotFound:
            return None

    def ingest(self, kb_id: str, filename: str, content: bytes) -> dict:
        """Synchronous register + process (used by internal callers such as the security corpus)."""
        doc = self.register(kb_id, filename, content)
        return self.process(doc["id"]) or doc

    def get(self, doc_id: str) -> dict:
        with self.db.connect() as c:
            row = c.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
        if not row:
            raise NotFound("Document not found.")
        return dict(row)

    def list(self, kb_id: str) -> list[dict]:
        self.kbs.get(kb_id)
        with self.db.connect() as c:
            return [dict(r) for r in c.execute("SELECT * FROM documents WHERE knowledge_base_id=? ORDER BY created_at DESC, rowid DESC", (kb_id,))]

    def delete(self, doc_id: str) -> None:
        doc = self.get(doc_id)
        self.store.delete_document(doc["knowledge_base_id"], doc_id)
        self.kbs.cache.invalidate_kb(doc["knowledge_base_id"])
        try:
            Path(doc["stored_path"]).unlink(missing_ok=True)
        except OSError:
            log.warning("could not remove stored file for %s", doc_id)
        with self.db.connect() as c:
            c.execute("DELETE FROM documents WHERE id=?", (doc_id,))
