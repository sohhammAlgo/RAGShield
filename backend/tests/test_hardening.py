import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.errors import EmbeddingUnavailable
from app.db.session import insert_row, update_row
from app.main import create_app
from app.ml.embeddings import SentenceTransformerEmbedder
from app.services.ingestion_service import RESTART_MSG
from tests.conftest import upload
from tests.helpers import FakeLLM, HashEmbedder, ScriptedJudge, make_pdf

API = "/api/v1"
TXT = b"Apple trees need sunlight and well drained soil. Apples are red or green fruit."


def mk(tmp_path, **kw):
    s = Settings(data_dir=tmp_path / "data", chunk_size=200, chunk_overlap=20, top_k=3, **kw)
    return s, create_app(s, kw.pop("embedder", HashEmbedder()), FakeLLM(), ScriptedJudge())


# ---------- asynchronous ingestion ----------
def test_upload_returns_202_pending_then_document_becomes_ready(client, kb):
    r = upload(client, kb["id"], "a.txt", TXT)
    assert r.status_code == 202 and (r.json()["status"], r.json()["chunk_count"]) == ("pending", 0)
    doc = client.get(f"{API}/documents/{r.json()['id']}").json()
    assert doc["status"] == "ready" and doc["chunk_count"] >= 1
    assert client.post(f"{API}/query", json={"knowledge_base_id": kb["id"], "question": "apple trees"}).json()["sources"][0]["filename"] == "a.txt"


def test_status_is_processing_while_the_embedder_runs(client, kb):
    seen = []
    ing = client.app.state.container.ingestion
    real = ing.embedder.embed

    def spy(texts):
        with client.app.state.container.db.connect() as c:
            seen.append(c.execute("SELECT status FROM documents").fetchone()[0])
        return real(texts)
    ing.embedder.embed = spy
    upload(client, kb["id"], "a.txt", TXT)
    assert "processing" in seen


def test_interrupted_documents_are_failed_and_partial_vectors_removed_on_restart(tmp_path):
    s, app1 = mk(tmp_path)
    with TestClient(app1) as c1:
        kb = c1.post(f"{API}/knowledge-bases", json={"name": "K"}).json()
        c = c1.app.state.container
        doc_id = upload(c1, kb["id"], "a.txt", TXT).json()["id"]
        with c.db.connect() as conn:                       # simulate a crash mid-indexing
            update_row(conn, "documents", doc_id, {"status": "processing", "chunk_count": 0})
        assert c.store.count(kb["id"]) >= 1                # partial vectors exist
    _, app2 = mk(tmp_path)
    with TestClient(app2) as c2:
        d = c2.get(f"{API}/documents/{doc_id}").json()
        assert d["status"] == "failed" and d["error_message"] == RESTART_MSG
        assert c2.app.state.container.store.count(kb["id"]) == 0


def test_document_deleted_during_indexing_leaves_no_orphaned_vectors(tmp_path):
    class Racing(HashEmbedder):
        def embed(self, texts):
            if self.hook:
                self.hook()
            return super().embed(texts)
    emb = Racing(); emb.hook = None
    s = Settings(data_dir=tmp_path / "data", chunk_size=200, chunk_overlap=20)
    with TestClient(create_app(s, emb, FakeLLM(), ScriptedJudge())) as c:
        c_ = c.app.state.container
        kb = c.post(f"{API}/knowledge-bases", json={"name": "K"}).json()
        doc = c_.ingestion.register(kb["id"], "a.txt", TXT)
        emb.hook = lambda: c_.ingestion.delete(doc["id"])  # the user deletes the document while it is being embedded
        assert c_.ingestion.process(doc["id"]) is None
        assert c_.store.count(kb["id"]) == 0
        assert c.get(f"{API}/documents/{doc['id']}").status_code == 404


def test_processing_a_missing_document_is_a_noop(client):
    assert client.app.state.container.ingestion.process("does-not-exist") is None


def test_concurrent_processing_indexes_every_document(client, kb):
    ing = client.app.state.container.ingestion
    docs = [ing.register(kb["id"], f"d{i}.txt", f"Document number {i} talks about fruit trees and soil {i * 7}.".encode()) for i in range(6)]
    with ThreadPoolExecutor(6) as pool:
        out = list(pool.map(lambda d: ing.process(d["id"]), docs))
    assert all(o["status"] == "ready" for o in out)
    assert client.app.state.container.store.count(kb["id"]) == sum(o["chunk_count"] for o in out)


def test_embedding_model_loads_once_under_concurrency(monkeypatch):
    loads = []

    class FakeST:
        def __init__(self, name):
            time.sleep(0.05); loads.append(name)
        def encode(self, texts, **kw):
            import numpy as np
            return np.ones((len(texts), 3))
    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=FakeST))
    e = SentenceTransformerEmbedder("m")
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda _: e.embed(["x"]), range(8)))
    assert loads == ["m"]


def test_missing_embedding_dependency_gives_actionable_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(EmbeddingUnavailable, match="sentence-transformers"):
        SentenceTransformerEmbedder("m").embed(["x"])


# ---------- extraction limits ----------
def test_pdf_page_limit_and_text_limit_fail_the_document_with_a_clear_message(tmp_path):
    s = Settings(data_dir=tmp_path / "data", chunk_size=200, chunk_overlap=20, max_pdf_pages=3, max_extracted_chars=150)
    with TestClient(create_app(s, HashEmbedder(), FakeLLM(), ScriptedJudge())) as c:
        kb = c.post(f"{API}/knowledge-bases", json={"name": "K"}).json()
        def final(r): return c.get(f"{API}/documents/{r.json()['id']}").json()
        d = final(upload(c, kb["id"], "many.pdf", make_pdf(["page"] * 5), "application/pdf"))
        assert d["status"] == "failed" and "5 pages" in d["error_message"] and "limit is 3" in d["error_message"]
        d = final(upload(c, kb["id"], "big.txt", b"x " * 100))
        assert d["status"] == "failed" and "more than 150 characters" in d["error_message"]
        assert final(upload(c, kb["id"], "ok.txt", b"short fruit text about apples"))["status"] == "ready"
        assert c.app.state.container.store.count(kb["id"]) == 1       # failed documents left no vectors


# ---------- request body limits ----------
@pytest.fixture
def small(tmp_path):
    s = Settings(data_dir=tmp_path / "data", max_upload_bytes=2_000, max_json_bytes=1_000, chunk_size=200, chunk_overlap=20)
    with TestClient(create_app(s, HashEmbedder(), FakeLLM(), ScriptedJudge()), raise_server_exceptions=False) as c:
        yield c


def test_oversized_json_is_rejected_before_parsing(small):
    r = small.post(f"{API}/knowledge-bases", content=b'{"name": "' + b"a" * 5_000 + b'"}', headers={"content-type": "application/json"})
    assert r.status_code == 413 and r.json() == {"error": {"code": "payload_too_large", "message": "Request body is too large."}}
    assert small.get(f"{API}/knowledge-bases").json() == []


def test_chunked_bodies_cannot_bypass_the_limit(small):
    def gen():
        for _ in range(50):
            yield b"a" * 200                                 # 10 kB with no Content-Length (chunked)
    r = small.post(f"{API}/knowledge-bases", content=gen(), headers={"content-type": "application/json"})
    assert r.status_code == 413 and r.json()["error"]["code"] == "payload_too_large"


def test_oversized_multipart_upload_is_rejected_and_nothing_is_stored(small, tmp_path):
    kb = small.post(f"{API}/knowledge-bases", json={"name": "K"}).json()
    r = upload(small, kb["id"], "big.txt", b"a" * 200_000)
    assert r.status_code == 413 and r.json()["error"]["code"] == "payload_too_large"
    assert small.get(f"{API}/knowledge-bases/{kb['id']}/documents").json() == []
    assert not list((tmp_path / "data" / "uploads").rglob("*.txt"))
    assert upload(small, kb["id"], "ok.txt", b"fruit trees " * 20).status_code == 202   # under the limit still works


def test_413_responses_still_carry_cors_headers(small):
    r = small.post(f"{API}/knowledge-bases", content=b"a" * 5_000, headers={"content-type": "application/json", "origin": "http://localhost:5173"})
    assert r.status_code == 413 and r.headers.get("access-control-allow-origin") == "http://localhost:5173"


# ---------- security headers ----------
def test_security_headers_on_api_responses_but_docs_remain_usable(client):
    h = client.get(f"{API}/health").headers
    assert h["x-content-type-options"] == "nosniff" and h["x-frame-options"] == "DENY" and h["referrer-policy"] == "no-referrer"
    assert h["cache-control"] == "no-store" and h["content-security-policy"] == "default-src 'none'; frame-ancestors 'none'"
    d = client.get("/docs")
    assert d.status_code == 200 and d.headers["x-content-type-options"] == "nosniff" and "content-security-policy" not in d.headers  # Swagger needs CDN assets


def test_error_responses_also_get_security_headers(client):
    r = client.get(f"{API}/knowledge-bases/nope")
    assert r.status_code == 404 and r.headers["x-content-type-options"] == "nosniff"


# ---------- injection-style inputs ----------
@pytest.mark.parametrize("kb_id", ["..%2F..%2Fetc", "%2e%2e", "a%00b", "x'; DROP TABLE documents;--", "kb1/../../x"])
def test_hostile_ids_never_reach_the_filesystem_or_sql(client, kb_id, settings):
    assert client.get(f"{API}/knowledge-bases/{kb_id}").status_code in (404, 405)
    assert upload(client, kb_id, "a.txt", TXT).status_code in (404, 405)
    assert client.delete(f"{API}/knowledge-bases/{kb_id}").status_code in (404, 405)
    assert not [p for p in settings.data_dir.rglob("*") if p.is_dir() and p.name.startswith("..")]
    with client.app.state.container.db.connect() as c:
        assert c.execute("SELECT COUNT(*) FROM sqlite_master WHERE name='documents'").fetchone()[0] == 1


def test_sql_helpers_reject_non_identifier_names(client):
    with client.app.state.container.db.connect() as c:
        with pytest.raises(ValueError):
            insert_row(c, "documents; DROP TABLE documents", {"id": "x"})
        with pytest.raises(ValueError):
            insert_row(c, "documents", {"id) VALUES ('x'); --": "x"})
        with pytest.raises(ValueError):
            update_row(c, "documents", "x", {"status = 'ready', id": "x"})


def test_hostile_text_is_stored_and_returned_verbatim_not_executed(client):
    name = "<script>alert(1)</script>' OR 1=1 --"
    kb = client.post(f"{API}/knowledge-bases", json={"name": name}).json()
    assert kb["name"] == name and client.get(f"{API}/knowledge-bases").json()[0]["name"] == name
    r = client.get(f"{API}/knowledge-bases")
    assert r.headers["content-type"].startswith("application/json") and r.headers["x-content-type-options"] == "nosniff"


# ---------- configuration / dependency guards ----------
@pytest.mark.parametrize("kw", [{"max_json_bytes": 0}, {"max_pdf_pages": 0}, {"max_extracted_chars": 0}, {"max_upload_bytes": 0}])
def test_size_limits_must_be_positive(kw):
    with pytest.raises(ValueError):
        Settings(**kw)


def test_chroma_is_only_used_embedded_never_as_a_server():
    """pip-audit reports advisories against Chroma's HTTP server/RBAC/trust_remote_code paths (no fixed release exists).
    RAGShield is not affected as long as it only uses the embedded PersistentClient; this guards that assumption."""
    banned = ("HttpClient", "AsyncHttpClient", "chromadb.server", "chroma run", "trust_remote_code", "chroma_server", "CHROMA_SERVER")
    hits = [(p.name, b) for p in Path("app").rglob("*.py") for b in banned if b in p.read_text()]
    assert hits == []
    assert "PersistentClient" in Path("app/retrieval/vector_store.py").read_text()
