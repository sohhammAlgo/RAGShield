import httpx
import pytest
from fastapi.testclient import TestClient

from app.core.errors import LLMTimeout, LLMUnavailable, ModelNotFound
from app.main import create_app
from app.ml.llm_client import OllamaClient
from tests.conftest import upload
from tests.helpers import FakeLLM, HashEmbedder, make_pdf

API = "/api/v1"
APPLES = b"Apples are red or green fruit. Apple trees need sunlight and well drained soil to grow."
TAX = b"Income tax returns must be filed before the deadline. Late filing attracts a penalty fee."


def test_health_reports_dependencies(client):
    body = client.get(f"{API}/health").json()
    assert body["status"] == "ok"
    assert body["dependencies"]["sqlite"]["ok"] and body["dependencies"]["chromadb"]["ok"]
    assert body["dependencies"]["embeddings"]["model"] == "test-hash-embedder"


def test_health_degraded_when_ollama_down(settings):
    app = create_app(settings, HashEmbedder(), OllamaClient("http://127.0.0.1:1", "m", 1))
    with TestClient(app) as c:
        body = c.get(f"{API}/health").json()
    assert body["status"] == "degraded" and body["dependencies"]["ollama"]["reachable"] is False


def test_kb_crud_and_validation(client):
    r = client.post(f"{API}/knowledge-bases", json={"name": "  Docs  ", "chunk_size": 300, "chunk_overlap": 30})
    assert r.status_code == 201
    kb = r.json()
    assert kb["name"] == "Docs" and kb["embedding_model"] == "test-hash-embedder" and kb["chunk_size"] == 300
    assert client.get(f"{API}/knowledge-bases/{kb['id']}").json()["id"] == kb["id"]
    assert len(client.get(f"{API}/knowledge-bases").json()) == 1
    assert client.post(f"{API}/knowledge-bases", json={"name": ""}).status_code == 422
    assert client.post(f"{API}/knowledge-bases", json={"name": "x", "chunk_size": 100, "chunk_overlap": 500}).status_code == 422
    assert client.delete(f"{API}/knowledge-bases/{kb['id']}").status_code == 204
    r = client.get(f"{API}/knowledge-bases/{kb['id']}")
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"


def test_upload_ingests_and_lists(client, kb):
    r = upload(client, kb["id"], "apples.txt", APPLES)
    assert r.status_code == 202 and r.json()["status"] == "pending"      # accepted; indexing runs in the background
    doc = client.get(f"{API}/documents/{r.json()['id']}").json()
    assert doc["status"] == "ready" and doc["chunk_count"] >= 1 and doc["filename"] == "apples.txt"
    assert "stored_path" not in doc  # server paths are not exposed
    assert len(client.get(f"{API}/knowledge-bases/{kb['id']}/documents").json()) == 1
    assert client.get(f"{API}/knowledge-bases/{kb['id']}").json()["document_count"] == 1


@pytest.mark.parametrize("name,data,code", [
    ("evil.exe", b"MZ", 415), ("big.txt", b"a" * 60_000, 413), ("bin.txt", b"a\x00b", 415),
    ("fake.pdf", b"hello", 415), ("empty.txt", b"", 422),
])
def test_invalid_uploads_rejected(client, kb, name, data, code):
    r = upload(client, kb["id"], name, data)
    assert r.status_code == code and "error" in r.json()
    assert client.get(f"{API}/knowledge-bases/{kb['id']}/documents").json() == []


def test_upload_path_traversal_filename_is_neutralised(client, kb, settings):
    r = upload(client, kb["id"], "../../../evil.txt", APPLES)
    assert r.status_code == 202 and r.json()["filename"] == "evil.txt"
    stored = list(settings.uploads_dir.rglob("*.txt"))
    assert len(stored) == 1 and settings.uploads_dir in stored[0].parents and stored[0].name != "evil.txt"


def test_duplicate_upload_conflict_and_unknown_kb(client, kb):
    assert upload(client, kb["id"], "a.txt", APPLES).status_code == 202
    assert upload(client, kb["id"], "b.txt", APPLES).status_code == 409
    assert upload(client, "nope", "a.txt", APPLES).status_code == 404


def test_corrupt_pdf_is_recorded_as_failed_not_500(client, kb):
    r = upload(client, kb["id"], "bad.pdf", b"%PDF-1.4 broken", "application/pdf")
    assert r.status_code == 202
    doc = client.get(f"{API}/documents/{r.json()['id']}").json()
    assert doc["status"] == "failed" and doc["error_message"] and "Traceback" not in doc["error_message"]


def test_query_returns_real_sources_ranked_by_relevance(client, kb, llm):
    upload(client, kb["id"], "apples.txt", APPLES)
    upload(client, kb["id"], "tax.txt", TAX)
    r = client.post(f"{API}/query", json={"knowledge_base_id": kb["id"], "question": "How do apple trees grow?", "top_k": 2})
    assert r.status_code == 200
    body = r.json()
    assert body["answer_source"] == "generated" and body["cache"]["hit"] is False and body["model"] == "fake-model" and body["answer"] == "Test answer [1]."
    assert body["sources"][0]["filename"] == "apples.txt"
    assert {"document_id", "chunk_id", "chunk_index", "page", "excerpt", "score"} <= set(body["sources"][0])
    assert body["sources"][0]["score"] > body["sources"][1]["score"]
    t = body["timing_ms"]
    assert t["total"] >= t["retrieval"] >= 0 and t["generation"] >= 0
    # the LLM received the real retrieved text, inside the labelled untrusted block
    assert "Apple trees need sunlight" in llm.calls[0][1]["content"]


def test_query_pdf_sources_carry_page_numbers(client, kb):
    upload(client, kb["id"], "g.pdf", make_pdf(["Cats purr softly", "Volcanoes erupt lava magma"]), "application/pdf")
    r = client.post(f"{API}/query", json={"knowledge_base_id": kb["id"], "question": "volcanoes lava", "top_k": 1})
    assert r.json()["sources"][0]["page"] == 2


def test_query_empty_kb_does_not_call_llm(client, kb, llm):
    body = client.post(f"{API}/query", json={"knowledge_base_id": kb["id"], "question": "anything"}).json()
    assert body["answer_source"] == "no_context" and body["sources"] == [] and body["model"] is None and llm.calls == []


def test_query_validation_and_unknown_kb(client, kb):
    assert client.post(f"{API}/query", json={"knowledge_base_id": kb["id"], "question": ""}).status_code == 422
    assert client.post(f"{API}/query", json={"knowledge_base_id": "x", "question": "hi"}).status_code == 404


@pytest.mark.parametrize("exc,status,code", [
    (LLMUnavailable("down"), 503, "llm_unavailable"), (ModelNotFound("pull it"), 503, "llm_model_missing"),
    (LLMTimeout("slow"), 504, "llm_timeout"),
])
def test_query_surfaces_llm_failures_with_actionable_errors(client, kb, llm, exc, status, code):
    upload(client, kb["id"], "a.txt", APPLES)
    llm.error = exc
    r = client.post(f"{API}/query", json={"knowledge_base_id": kb["id"], "question": "apples"})
    assert r.status_code == status and r.json()["error"]["code"] == code


def test_delete_document_removes_file_and_vectors(client, kb, settings):
    doc = upload(client, kb["id"], "a.txt", APPLES).json()
    store = client.app.state.container.store
    assert store.count(kb["id"]) >= 1
    assert client.delete(f"{API}/documents/{doc['id']}").status_code == 204
    assert store.count(kb["id"]) == 0 and not list(settings.uploads_dir.rglob("*.txt"))
    assert client.get(f"{API}/documents/{doc['id']}").status_code == 404


def test_delete_kb_cleans_files_documents_and_collection(client, kb, settings):
    doc = upload(client, kb["id"], "a.txt", APPLES).json()
    client.delete(f"{API}/knowledge-bases/{kb['id']}")
    assert not (settings.uploads_dir / kb["id"]).exists()
    assert client.get(f"{API}/documents/{doc['id']}").status_code == 404
    with client.app.state.container.db.connect() as c:
        assert c.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 0


def test_data_persists_across_restart(settings):
    llm = FakeLLM()
    with TestClient(create_app(settings, HashEmbedder(), llm)) as c1:
        kb = c1.post(f"{API}/knowledge-bases", json={"name": "P"}).json()
        upload(c1, kb["id"], "apples.txt", APPLES)
    with TestClient(create_app(settings, HashEmbedder(), llm)) as c2:  # fresh app, same data dir
        assert c2.get(f"{API}/knowledge-bases/{kb['id']}").json()["document_count"] == 1
        r = c2.post(f"{API}/query", json={"knowledge_base_id": kb["id"], "question": "apple trees"})
        assert r.json()["sources"][0]["filename"] == "apples.txt"


def test_embedding_model_mismatch_is_refused(settings):
    with TestClient(create_app(settings, HashEmbedder("model-A"), FakeLLM())) as c1:
        kb = c1.post(f"{API}/knowledge-bases", json={"name": "M"}).json()
        upload(c1, kb["id"], "a.txt", APPLES)
    with TestClient(create_app(settings, HashEmbedder("model-B"), FakeLLM())) as c2:
        r = c2.post(f"{API}/query", json={"knowledge_base_id": kb["id"], "question": "apples"})
        assert r.status_code == 409 and r.json()["error"]["code"] == "embedding_model_mismatch"


def test_unhandled_errors_do_not_leak_stack_traces(client, kb, monkeypatch):
    monkeypatch.setattr(client.app.state.container.rag, "query", lambda *a, **k: 1 / 0)
    r = client.post(f"{API}/query", json={"knowledge_base_id": kb["id"], "question": "x"})
    assert r.status_code == 500 and r.json() == {"error": {"code": "internal_error", "message": "Internal server error."}}


def test_cors_allows_only_configured_origin(client):
    ok = client.options(f"{API}/health", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"})
    bad = client.options(f"{API}/health", headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "GET"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert "access-control-allow-origin" not in bad.headers


def test_ollama_client_error_mapping(monkeypatch):
    c = OllamaClient("http://x", "m", 1)

    def boom(exc):
        def _f(*a, **k):
            raise exc
        return _f

    monkeypatch.setattr(httpx, "post", boom(httpx.ConnectError("no")))
    with pytest.raises(LLMUnavailable):
        c.chat([{"role": "user", "content": "hi"}])
    monkeypatch.setattr(httpx, "post", boom(httpx.ReadTimeout("slow")))
    with pytest.raises(LLMTimeout):
        c.chat([])
    monkeypatch.setattr(httpx, "post", lambda *a, **k: httpx.Response(404, json={"error": "model not found"}))
    with pytest.raises(ModelNotFound, match="ollama pull m"):
        c.chat([])
    monkeypatch.setattr(httpx, "post", lambda *a, **k: httpx.Response(
        200, json={"message": {"content": " hi "}, "prompt_eval_count": 7, "eval_count": 3}))
    r = c.chat([])
    assert (r.text, r.prompt_tokens, r.completion_tokens) == ("hi", 7, 3)


def test_ollama_status_model_matching(monkeypatch):
    c = OllamaClient("http://x", "llama3.2", 1)
    monkeypatch.setattr(httpx, "get", lambda *a, **k: httpx.Response(
        200, json={"models": [{"name": "llama3.2:latest"}]}, request=httpx.Request("GET", "http://x")))
    assert c.status() == {"reachable": True, "model": "llama3.2", "model_available": True}
    monkeypatch.setattr(httpx, "get", lambda *a, **k: httpx.Response(
        200, json={"models": [{"name": "other:1b"}]}, request=httpx.Request("GET", "http://x")))
    assert c.status()["model_available"] is False
