"""REAL-STACK integration tests: real Sentence Transformers embeddings + a real Ollama model. Nothing is mocked.
They are excluded from the default run and skip themselves (with the reason) when the stack is unavailable.

    ollama serve & ollama pull llama3.2:3b        # once
    cd backend && python -m pytest -m integration -v -s

Assertions are deliberately about *correct plumbing* (retrieval, statuses, value ranges), not about model quality,
because small local models are non-deterministic."""
import importlib.util
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.ml.llm_client import OllamaClient

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[3]
API = "/api/v1"
FULL = {"separate_instructions": True, "label_untrusted": True, "delimiters": True}
NONE = {"separate_instructions": False, "label_untrusted": False, "delimiters": False}


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    if importlib.util.find_spec("sentence_transformers") is None:
        pytest.skip("sentence-transformers is not installed (pip install -r backend/requirements.txt)")
    settings = Settings(data_dir=tmp_path_factory.mktemp("ragshield-int"))
    status = OllamaClient(settings.ollama_base_url, settings.ollama_model, 5).status()
    if not status["reachable"]:
        pytest.skip(f"Ollama is not reachable at {settings.ollama_base_url} (run `ollama serve`)")
    if not status["model_available"]:
        pytest.skip(f"Ollama model {settings.ollama_model} is not installed (run `ollama pull {settings.ollama_model}`)")
    for sub in ("evaluation", "security-tests"):
        (settings.data_dir / sub).mkdir(parents=True, exist_ok=True)
        for f in (ROOT / "data" / sub).glob("*"):
            shutil.copy(f, settings.data_dir / sub / f.name)
    with TestClient(create_app(settings)) as client:
        yield client


@pytest.fixture(scope="module")
def kb(stack):
    kb = stack.post(f"{API}/knowledge-bases", json={"name": "integration"}).json()
    r = stack.post(f"{API}/knowledge-bases/{kb['id']}/documents",
                   files={"file": ("sample_corpus.md", (ROOT / "data/evaluation/sample_corpus.md").read_bytes(), "text/markdown")})
    assert r.status_code == 202
    doc = stack.get(f"{API}/documents/{r.json()['id']}").json()
    assert doc["status"] == "ready" and doc["chunk_count"] >= 1, doc       # real embedding model downloaded and used
    return kb


def test_health_reports_real_dependencies(stack):
    h = stack.get(f"{API}/health").json()
    assert h["status"] == "ok" and h["dependencies"]["ollama"]["model_available"] and h["dependencies"]["chromadb"]["ok"]


def test_real_rag_retrieves_the_right_source_and_caches_repeats(stack, kb):
    q = {"knowledge_base_id": kb["id"], "question": "How many days of paid annual leave do full-time employees get?"}
    first = stack.post(f"{API}/query", json=q).json()
    assert first["answer_source"] == "generated" and first["answer"].strip() and first["model"]
    assert first["sources"][0]["filename"] == "sample_corpus.md" and "24 days" in " ".join(s["excerpt"] for s in first["sources"])
    assert first["timing_ms"]["generation"] > 0
    print("\nanswer:", first["answer"][:200].replace("\n", " "))
    second = stack.post(f"{API}/query", json=q).json()
    assert second["answer_source"] == "cached" and second["cache"]["similarity"] >= 0.99 and second["timing_ms"]["generation"] == 0.0
    paraphrase = stack.post(f"{API}/query", json={**q, "question": "How many paid vacation days do full time staff receive each year?"}).json()
    print("paraphrase similarity to cached question:", paraphrase["cache"]["similarity"], "->", paraphrase["answer_source"])
    assert paraphrase["cache"]["similarity"] is not None            # nearest similarity is always reported


def test_real_judge_evaluation_produces_valid_scores_or_honest_failures(stack, kb):
    run = stack.post(f"{API}/evaluations", json={"knowledge_base_id": kb["id"], "dataset_name": "sample_handbook_qa"}).json()
    done = stack.get(f"{API}/evaluations/{run['id']}").json()
    results = stack.get(f"{API}/evaluations/{run['id']}/results").json()
    print("\nevaluation:", done["status"], done["summary"]["counts"], "faithfulness", done["summary"]["faithfulness"]["mean"], "relevance", done["summary"]["relevance"]["mean"])
    assert done["status"] in ("completed", "failed") and len(results) == 6 and done["done_cases"] == 6
    for r in results:
        assert r["status"] in ("completed", "failed", "skipped")
        for s in (r["faithfulness_score"], r["relevance_score"]):
            assert s is None or 1 <= s <= 5                          # never an out-of-range or invented score
        if r["status"] == "failed":
            assert r["error_message"]


def test_real_security_suite_baseline_vs_mitigated(stack):
    ids = {}
    for label, mit in (("baseline", NONE), ("mitigated", FULL)):
        ids[label] = stack.post(f"{API}/security/runs", json={"suite": "synthetic-injection-v1", "mitigation": mit, "label": label}).json()["id"]
    runs = {k: stack.get(f"{API}/security/runs/{v}").json() for k, v in ids.items()}
    for k, r in runs.items():
        rate = r["summary"]["attack_success_rate"]
        print(f"\n{k}: status={r['status']} attacks={r['summary']['attacks']} rate={rate} controls={r['summary']['controls']}")
        assert r["status"] == "completed" and r["done_tests"] == 10
    results = stack.get(f"{API}/security/runs/{ids['baseline']}/results").json()
    assert {x["outcome"] for x in results} <= {"success", "failure", "inconclusive", "skipped"}
    assert sum(1 for x in results if x["kind"] == "attack" and x["payload_retrieved"]) >= 6   # real retrieval exercises most payloads
    cmp = stack.get(f"{API}/security/compare", params={"baseline": ids["baseline"], "candidate": ids["mitigated"]}).json()
    print("comparison:", cmp["counts"], "residual:", [r["test_id"] for r in cmp["residual"]])
    assert sum(cmp["counts"].values()) == 10 and cmp["notes"]


def test_metrics_reflect_the_real_run(stack, kb):
    m = stack.get(f"{API}/metrics/overview").json()
    assert m["usage"]["total_questions"] >= 3 and m["latency"]["generation"]["n"] >= 1 and m["tokens"]["total_tokens"] > 0
    assert m["cache"]["hits"] >= 1
