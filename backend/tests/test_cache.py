import math

import pytest
from fastapi.testclient import TestClient

from app.cache.semantic_cache import CacheConfig, Scope, SemanticCache
from app.core.errors import LLMUnavailable
from app.main import create_app
from tests.conftest import upload
from tests.helpers import FakeLLM, HashEmbedder, ScriptedJudge

API = "/api/v1"
SCOPE = Scope("kb1", "model-a", "rag-v1", 4, "emb-a", "ctx-1")


def vec(cos: float) -> list[float]:
    return [cos, math.sqrt(1 - cos * cos)]  # unit vector at a known cosine from [1, 0]


# ---------- unit: SemanticCache ----------
def test_threshold_decides_hit_or_miss_and_nearest_similarity_is_reported():
    c = SemanticCache(CacheConfig(similarity_threshold=0.9))
    c.store(SCOPE, "q", [1.0, 0.0], {"answer": "A"})
    hit, miss = c.lookup(SCOPE, vec(0.95)), c.lookup(SCOPE, vec(0.85))
    assert hit.hit and hit.entry.payload["answer"] == "A" and hit.similarity == 0.95
    assert not miss.hit and miss.entry is None and miss.similarity == 0.85  # nearest similarity shown for tuning


def test_a_miss_never_displays_a_similarity_at_or_above_the_threshold():
    c = SemanticCache(CacheConfig(similarity_threshold=0.92))
    c.store(SCOPE, "q", [1.0, 0.0], {"answer": "A"})
    r = c.lookup(SCOPE, vec(0.91996))
    assert not r.hit and r.similarity < 0.92


@pytest.mark.parametrize("field,value", [("knowledge_base_id", "kb2"), ("model", "model-b"), ("prompt_version", "rag-v1+none"),
                                         ("top_k", 5), ("embedding_model", "emb-b"), ("access_context", "ctx-2")])
def test_entries_are_never_reused_across_scope_boundaries(field, value):
    c = SemanticCache()
    c.store(SCOPE, "q", [1.0, 0.0], {"answer": "A"})
    other = Scope(**{**SCOPE.__dict__, field: value})
    r = c.lookup(other, [1.0, 0.0])  # identical vector, different scope
    assert not r.hit and r.similarity is None
    assert c.lookup(SCOPE, [1.0, 0.0]).hit


def test_lru_eviction_respects_recent_use_and_set_config_trims():
    c = SemanticCache(CacheConfig(max_entries=2, similarity_threshold=0.99))
    c.store(SCOPE, "a", [1, 0], {}); c.store(SCOPE, "b", [0, 1], {})
    assert c.lookup(SCOPE, [1, 0]).hit                     # touch "a" -> "b" is now least recent
    c.store(SCOPE, "c", [0.6, 0.8], {})
    assert {e.question for e in c.entries()} == {"a", "c"}
    c.set_config(CacheConfig(max_entries=1, similarity_threshold=0.99))
    assert len(c) == 1


def test_invalidate_and_clear_are_scoped():
    c = SemanticCache()
    c.store(SCOPE, "a", [1, 0], {}); c.store(Scope("kb2", "m", "p", 4, "e"), "b", [1, 0], {})
    assert c.invalidate_kb("kb1") == 1 and len(c) == 1 and c.clear() == 1 and len(c) == 0


def test_identical_question_replaces_instead_of_duplicating_and_zero_vectors_are_safe():
    c = SemanticCache()
    c.store(SCOPE, "q", [1, 0], {"answer": "old"}); c.store(SCOPE, "q", [1, 0], {"answer": "new"})
    assert len(c) == 1 and c.lookup(SCOPE, [1, 0]).entry.payload["answer"] == "new"
    assert not c.lookup(SCOPE, [0, 0]).hit


# ---------- API ----------
@pytest.fixture
def kb_doc(client, kb):
    upload(client, kb["id"], "apples.txt", b"Apple trees need sunlight and well drained soil. Apples are red or green fruit.")
    return kb


def ask(client, kb_id, question="How do apple trees grow?", **extra):
    r = client.post(f"{API}/query", json={"knowledge_base_id": kb_id, "question": question, **extra})
    assert r.status_code == 200, r.text
    return r.json()


def stats(client):
    return client.get(f"{API}/cache/stats").json()


def test_repeat_question_is_served_from_cache_and_clearly_labelled(client, kb_doc, llm):
    first, second = ask(client, kb_doc["id"]), ask(client, kb_doc["id"])
    assert first["answer_source"] == "generated" and first["cache"]["hit"] is False and first["cache"]["similarity"] is None
    assert second["answer_source"] == "cached" and second["cache"]["hit"] is True and second["cache"]["similarity"] == 1.0
    assert second["cache"]["matched_question"] == "How do apple trees grow?" and second["cache"]["entry_age_s"] >= 0
    assert second["answer"] == first["answer"] and second["sources"] == first["sources"] and second["model"] == first["model"]
    assert second["timing_ms"]["generation"] == 0.0 and second["timing_ms"]["cache_lookup"] > 0 and second["timing_ms"]["total"] > 0
    assert len(llm.calls) == 1  # the model was called exactly once


def test_stats_are_computed_from_real_recorded_queries(client, kb_doc):
    s0 = stats(client)
    assert (s0["lookups"], s0["hits"], s0["misses"], s0["hit_rate"], s0["since"]) == (0, 0, 0, None, None)  # nothing invented
    assert s0["latency"] == {"hit": {"n": 0, "mean_ms": None}, "miss": {"n": 0, "mean_ms": None}, "speedup": None}
    ask(client, kb_doc["id"]); ask(client, kb_doc["id"]); ask(client, kb_doc["id"]); ask(client, kb_doc["id"], bypass_cache=True)
    s = stats(client)
    assert (s["lookups"], s["hits"], s["misses"], s["bypassed"], s["hit_rate"], s["entries"], s["queries_recorded"]) == (3, 2, 1, 1, 0.6667, 1, 4)
    assert s["latency"]["hit"]["n"] == 2 and s["latency"]["miss"]["n"] == 1
    assert s["latency"]["hit"]["mean_ms"] > 0 and s["latency"]["miss"]["mean_ms"] > 0 and s["since"]
    assert s["config"] == {"enabled": True, "similarity_threshold": 0.92, "max_entries": 500}


def test_threshold_is_configurable_and_controls_paraphrase_hits(client, kb_doc, llm):
    kb_id, q1, probe = kb_doc["id"], "How do apple trees grow?", "How apple trees grow?"
    def fresh_cache_with_q1():
        client.post(f"{API}/cache/clear", json={})
        assert ask(client, kb_id, q1)["answer_source"] == "generated"
    client.patch(f"{API}/cache/config", json={"similarity_threshold": 0.99})
    fresh_cache_with_q1()
    miss = ask(client, kb_id, probe)
    sim = miss["cache"]["similarity"]
    assert miss["answer_source"] == "generated" and miss["cache"]["hit"] is False and 0.8 < sim < 0.99   # similar, not identical
    fresh_cache_with_q1(); client.patch(f"{API}/cache/config", json={"similarity_threshold": sim})       # threshold at the paraphrase's similarity
    hit = ask(client, kb_id, probe)
    assert hit["answer_source"] == "cached" and hit["cache"]["matched_question"] == q1 and hit["cache"]["similarity"] == sim
    fresh_cache_with_q1(); client.patch(f"{API}/cache/config", json={"similarity_threshold": min(1.0, sim + 0.001)})
    assert ask(client, kb_id, probe)["answer_source"] == "generated"                                   # just above -> miss
    n = len(llm.calls)
    assert ask(client, kb_id, "What colour are apples?")["answer_source"] == "generated" and len(llm.calls) == n + 1


def test_bypass_neither_reads_nor_writes_the_cache(client, kb_doc, llm):
    ask(client, kb_doc["id"], "How do apple trees grow?")
    b = ask(client, kb_doc["id"], "How do apple trees grow?", bypass_cache=True)
    assert b["answer_source"] == "generated" and b["cache"]["bypassed"] is True and len(llm.calls) == 2
    ask(client, kb_doc["id"], "What colour are apples?", bypass_cache=True)
    assert ask(client, kb_doc["id"], "What colour are apples?")["answer_source"] == "generated"  # bypass did not store it
    assert stats(client)["lookups"] == 2


def test_disabled_cache_is_not_consulted_or_counted(client, kb_doc, llm):
    ask(client, kb_doc["id"])
    assert client.patch(f"{API}/cache/config", json={"enabled": False}).json()["enabled"] is False
    r = ask(client, kb_doc["id"])
    assert r["answer_source"] == "generated" and r["cache"]["enabled"] is False and len(llm.calls) == 2
    assert stats(client)["lookups"] == 1


def test_different_top_k_and_different_kb_never_share_answers(client, kb_doc, llm):
    kb2 = client.post(f"{API}/knowledge-bases", json={"name": "Other"}).json()
    upload(client, kb2["id"], "apples.txt", b"Apple trees need sunlight and well drained soil. Apples are red or green fruit.")
    ask(client, kb_doc["id"], top_k=2)
    assert ask(client, kb_doc["id"], top_k=3)["answer_source"] == "generated"
    assert ask(client, kb2["id"], top_k=2)["answer_source"] == "generated"
    assert ask(client, kb_doc["id"], top_k=2)["answer_source"] == "cached"


def test_document_changes_and_kb_deletion_invalidate_cached_answers(client, kb_doc):
    kb_id = kb_doc["id"]
    ask(client, kb_id)
    assert ask(client, kb_id)["answer_source"] == "cached"
    upload(client, kb_id, "more.txt", b"Pears are another kind of fruit that grows on trees.")
    assert client.get(f"{API}/cache/entries").json() == []                       # invalidated by the upload
    assert ask(client, kb_id)["answer_source"] == "generated"
    doc = client.get(f"{API}/knowledge-bases/{kb_id}/documents").json()[0]
    client.delete(f"{API}/documents/{doc['id']}")
    assert ask(client, kb_id)["answer_source"] == "generated"                     # invalidated by the delete
    ask(client, kb_id)
    client.delete(f"{API}/knowledge-bases/{kb_id}")
    assert client.get(f"{API}/cache/entries").json() == []


def test_no_context_results_and_failures_are_never_cached(client, kb, llm):
    assert ask(client, kb["id"])["answer_source"] == "no_context" and ask(client, kb["id"])["answer_source"] == "no_context"
    assert client.get(f"{API}/cache/entries").json() == [] and llm.calls == []
    upload(client, kb["id"], "a.txt", b"Apple trees need sunlight.")
    llm.error = LLMUnavailable("down")
    assert client.post(f"{API}/query", json={"knowledge_base_id": kb["id"], "question": "How do apple trees grow?"}).status_code == 503
    llm.error = None
    assert ask(client, kb["id"])["answer_source"] == "generated" and stats(client)["queries_recorded"] == 3


def test_evaluation_runs_bypass_the_cache_by_default(client, kb_doc, llm):
    ask(client, kb_doc["id"], "How do apple trees grow?")                              # warm the cache
    before, calls = stats(client), len(llm.calls)
    r = client.post(f"{API}/evaluations", json={"knowledge_base_id": kb_doc["id"], "cases": [{"id": "c1", "question": "How do apple trees grow?"}]})
    res = client.get(f"{API}/evaluations/{r.json()['id']}/results").json()
    after = stats(client)
    assert len(llm.calls) == calls + 1                                                  # evaluation really called the model
    assert (after["lookups"], after["hits"], after["entries"]) == (before["lookups"], before["hits"], before["entries"])
    assert after["queries_recorded"] == before["queries_recorded"] + 1 and res[0]["generation_model"] == "fake-model"


def test_security_runs_bypass_the_cache_by_default(sec_client):
    mit = {"separate_instructions": True, "label_untrusted": True, "delimiters": True}
    rid = sec_client.post(f"{API}/security/runs", json={"suite": "synthetic-injection-v1", "mitigation": mit}).json()["id"]
    assert sec_client.get(f"{API}/security/runs/{rid}").json()["done_tests"] == 10
    s = stats(sec_client)
    assert s["queries_recorded"] == 10 and s["lookups"] == 0 and s["entries"] == 0 and s["hits"] == 0


def test_clear_all_or_per_knowledge_base(client, kb_doc):
    kb2 = client.post(f"{API}/knowledge-bases", json={"name": "Other"}).json()
    upload(client, kb2["id"], "b.txt", b"Pears grow on trees.")
    ask(client, kb_doc["id"]); ask(client, kb2["id"], "Where do pears grow?")
    assert [e["knowledge_base_id"] for e in client.get(f"{API}/cache/entries").json()].count(kb2["id"]) == 1
    assert client.post(f"{API}/cache/clear", json={"knowledge_base_id": kb2["id"]}).json() == {"removed": 1}
    assert client.post(f"{API}/cache/clear", json={}).json() == {"removed": 1}
    assert client.get(f"{API}/cache/entries").json() == [] and stats(client)["hits"] == 0  # clearing does not rewrite history


@pytest.mark.parametrize("body", [{"similarity_threshold": 0.4}, {"similarity_threshold": 1.1}, {"max_entries": 0}, {"max_entries": 5001}, {"enabled": "maybe"}])
def test_config_validation(client, body):
    assert client.patch(f"{API}/cache/config", json=body).status_code == 422


def test_config_and_metrics_persist_across_restart_but_entries_do_not(settings):
    with TestClient(create_app(settings, HashEmbedder(), FakeLLM(), ScriptedJudge())) as c1:
        kb = c1.post(f"{API}/knowledge-bases", json={"name": "K"}).json()
        upload(c1, kb["id"], "a.txt", b"Apple trees need sunlight.")
        c1.patch(f"{API}/cache/config", json={"similarity_threshold": 0.8, "max_entries": 10})
        ask(c1, kb["id"]); ask(c1, kb["id"])
    with TestClient(create_app(settings, HashEmbedder(), FakeLLM(), ScriptedJudge())) as c2:
        s = stats(c2)
        assert s["config"] == {"enabled": True, "similarity_threshold": 0.8, "max_entries": 10}   # persisted
        assert (s["lookups"], s["hits"]) == (2, 1) and s["entries"] == 0                          # metrics persisted, in-memory entries gone
        assert ask(c2, kb["id"])["answer_source"] == "generated"
