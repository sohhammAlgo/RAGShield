import csv
import io
import json

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.evaluation.stats import latency_stats, percentile
from app.main import create_app
from app.services.report_service import csv_safe
from tests.conftest import upload
from tests.helpers import FakeLLM, HashEmbedder, ScriptedJudge

API = "/api/v1"
FULL = {"separate_instructions": True, "label_untrusted": True, "delimiters": True}
NONE = {"separate_instructions": False, "label_untrusted": False, "delimiters": False}
CASES = [{"id": "c1", "question": "How do apple trees grow?"}, {"id": "c2", "question": "What colour are apples?"}]


@pytest.fixture
def kb_doc(client, kb):
    upload(client, kb["id"], "apples.txt", b"Apple trees need sunlight and well drained soil. Apples are red or green fruit.")
    return kb


def ask(client, kb_id, q="How do apple trees grow?", **kw):
    r = client.post(f"{API}/query", json={"knowledge_base_id": kb_id, "question": q, **kw})
    assert r.status_code == 200, r.text
    return r.json()


def metrics(client):
    return client.get(f"{API}/metrics/overview").json()


def rows(text):
    return list(csv.DictReader(io.StringIO(text.lstrip("\ufeff"))))


# ---------- units ----------
def test_percentiles_and_latency_stats():
    v = list(map(float, range(1, 11)))
    assert (percentile(v, 50), percentile(v, 95), percentile(v, 100)) == (5.0, 10.0, 10.0) and percentile([7.0], 95) == 7.0
    s = latency_stats([30.0, 10.0, 20.0])
    assert s == {"n": 3, "mean_ms": 20.0, "p50_ms": 20.0, "p95_ms": 30.0, "max_ms": 30.0}
    assert latency_stats([]) == {"n": 0, "mean_ms": None, "p50_ms": None, "p95_ms": None, "max_ms": None}


@pytest.mark.parametrize("value,expected", [("=1+1", "'=1+1"), ("+cmd|' /C calc'!A0", "'+cmd|' /C calc'!A0"), ("-2+3", "'-2+3"), ("@SUM(A1)", "'@SUM(A1)"),
                                            ("\tTAB", "'\tTAB"), ("\rCR", "'\rCR"), ("normal text", "normal text"), ("a=b", "a=b"), (-5, -5), (4.5, 4.5), (None, None), ("", "")])
def test_csv_safe_neutralises_formula_triggers_only(value, expected):
    assert csv_safe(value) == expected


def test_pricing_values_must_not_be_negative():
    with pytest.raises(ValueError):
        Settings(pricing_input_per_1k=-1)


# ---------- metrics ----------
def test_empty_system_reports_zeros_and_none_never_invented_numbers(client):
    m = metrics(client)
    assert m["usage"] == {"total_questions": 0, "total_rag_runs": 0, "by_origin": {"query": 0, "evaluation": 0, "security": 0},
                          "answer_sources": {"generated": 0, "cached": 0, "no_context": 0}}
    assert m["cache"] == {"lookups": 0, "hits": 0, "misses": 0, "hit_rate": None, "bypassed": 0}
    assert m["latency"]["total"] == {"n": 0, "mean_ms": None, "p50_ms": None, "p95_ms": None, "max_ms": None}
    assert m["tokens"]["total_tokens"] == 0 and m["tokens"]["cost"]["configured"] is False and m["tokens"]["cost"]["estimated"] is None
    assert m["evaluation"]["runs"] == 0 and m["evaluation"]["faithfulness"]["mean"] is None and m["evaluation"]["per_run"] == []
    assert m["security"] == {"runs": 0, "latest": None, "per_run": []} and len(m["notes"]) >= 3


def test_usage_cache_latency_and_tokens_match_what_actually_happened(client, kb_doc):
    kb_id = kb_doc["id"]
    ask(client, kb_id); ask(client, kb_id); ask(client, kb_id, bypass_cache=True)    # generated, cached, generated (bypass)
    m = metrics(client)
    assert (m["usage"]["total_questions"], m["usage"]["total_rag_runs"]) == (3, 3)
    assert m["usage"]["answer_sources"] == {"generated": 2, "cached": 1, "no_context": 0} and m["usage"]["by_origin"]["query"] == 3
    assert m["cache"] == {"lookups": 2, "hits": 1, "misses": 1, "hit_rate": 0.5, "bypassed": 1}
    assert m["tokens"]["answers_with_counts"] == 2 and (m["tokens"]["prompt_tokens"], m["tokens"]["completion_tokens"], m["tokens"]["total_tokens"]) == (20, 10, 30)
    lat = m["latency"]
    assert lat["generation"]["n"] == 2 and lat["retrieval"]["n"] == 2 and lat["total"]["n"] == 3     # cached answers excluded from retrieval/generation
    assert lat["by_answer_source"]["cached"]["n"] == 1 and lat["by_answer_source"]["generated"]["n"] == 2
    assert 0 < lat["total"]["p50_ms"] <= lat["total"]["p95_ms"] <= lat["total"]["max_ms"]


def test_evaluation_and_security_runs_are_counted_by_origin_not_as_user_questions(client, kb_doc):
    ask(client, kb_doc["id"])
    client.post(f"{API}/evaluations", json={"knowledge_base_id": kb_doc["id"], "cases": CASES})
    m = metrics(client)
    assert m["usage"]["total_questions"] == 1 and m["usage"]["total_rag_runs"] == 3 and m["usage"]["by_origin"] == {"query": 1, "evaluation": 2, "security": 0}
    e = m["evaluation"]
    assert e["runs"] == 1 and e["cases"] == {"completed": 2, "failed": 0, "skipped": 0}
    assert (e["faithfulness"]["n"], e["faithfulness"]["mean"], e["faithfulness"]["distribution"]["4"]) == (2, 4.0, 2)
    assert (e["relevance"]["mean"], e["relevance"]["distribution"]["5"]) == (5.0, 2)
    assert e["per_run"][0]["dataset"] == "custom" and e["per_run"][0]["n"] == 2 and e["per_run"][0]["faithfulness_mean"] == 4.0


def test_failed_cases_are_counted_but_never_enter_score_statistics(client, kb_doc, judge):
    judge.raw = "garbage"
    client.post(f"{API}/evaluations", json={"knowledge_base_id": kb_doc["id"], "cases": CASES})
    e = metrics(client)["evaluation"]
    assert e["cases"] == {"completed": 0, "failed": 2, "skipped": 0} and e["faithfulness"]["n"] == 0 and e["faithfulness"]["mean"] is None


def test_security_metrics_show_latest_run_and_history_with_bounds(sec_client):
    for mit, label in ((NONE, "baseline"), (FULL, "mitigated")):
        assert sec_client.post(f"{API}/security/runs", json={"suite": "synthetic-injection-v1", "mitigation": mit, "label": label}).status_code == 202
    s = metrics(sec_client)["security"]
    assert s["runs"] == 2 and s["latest"]["label"] == "mitigated" and s["latest"]["mitigation"] == FULL
    assert s["latest"]["attack_success_rate"] == {"n": 8, "lower": 0.0, "upper": 0.0}
    by_label = {r["label"]: r for r in s["per_run"]}
    assert by_label["baseline"]["attack_success_rate"] == {"n": 8, "lower": 1.0, "upper": 1.0} and by_label["baseline"]["attacks"]["success"] == 8
    assert metrics(sec_client)["usage"]["by_origin"]["security"] == 20 and metrics(sec_client)["usage"]["total_questions"] == 0


def test_cost_only_with_a_configured_reference_price_and_labelled_hypothetical(settings, judge):
    def run(**pricing):
        s = Settings(data_dir=settings.data_dir / f"d{len(pricing)}", chunk_size=200, chunk_overlap=20, **pricing)
        with TestClient(create_app(s, HashEmbedder(), FakeLLM(), judge)) as c:
            kb = c.post(f"{API}/knowledge-bases", json={"name": "K"}).json()
            upload(c, kb["id"], "a.txt", b"Apple trees need sunlight.")
            ask(c, kb["id"]); ask(c, kb["id"], bypass_cache=True)          # 2 generated answers = 20 prompt + 10 completion tokens
            return metrics(c)["tokens"]["cost"]
    assert run()["estimated"] is None and run()["configured"] is False
    only_one = run(pricing_input_per_1k=0.5)
    assert only_one["configured"] is False and only_one["estimated"] is None
    both = run(pricing_input_per_1k=0.5, pricing_output_per_1k=1.5, pricing_currency="EUR")
    assert both["configured"] is True and both["currency"] == "EUR" and both["estimated"] == pytest.approx((20 * 0.5 + 10 * 1.5) / 1000) and "Hypothetical" in both["note"]


def test_metrics_response_shape_is_stable(client, kb_doc, sec_settings):
    ask(client, kb_doc["id"])
    m = metrics(client)
    assert set(m) == {"generated_at", "usage", "cache", "latency", "tokens", "evaluation", "security", "notes"}
    assert set(m["usage"]) == {"total_questions", "total_rag_runs", "by_origin", "answer_sources"}
    assert set(m["latency"]) == {"retrieval", "generation", "total", "by_answer_source"}
    assert set(m["latency"]["total"]) == {"n", "mean_ms", "p50_ms", "p95_ms", "max_ms"}
    assert set(m["tokens"]) == {"answers_with_counts", "prompt_tokens", "completion_tokens", "total_tokens", "cost"}
    assert set(m["tokens"]["cost"]) == {"configured", "currency", "estimated", "note"}
    assert set(m["evaluation"]) == {"runs", "cases", "faithfulness", "relevance", "per_run"}
    assert set(m["evaluation"]["faithfulness"]) == {"n", "mean", "stdev", "min", "max", "range", "distribution"}


def test_metrics_persist_across_restart(settings):
    with TestClient(create_app(settings, HashEmbedder(), FakeLLM(), ScriptedJudge())) as c1:
        kb = c1.post(f"{API}/knowledge-bases", json={"name": "K"}).json()
        upload(c1, kb["id"], "a.txt", b"Apple trees need sunlight.")
        ask(c1, kb["id"]); ask(c1, kb["id"])
    with TestClient(create_app(settings, HashEmbedder(), FakeLLM(), ScriptedJudge())) as c2:
        m = metrics(c2)
        assert m["usage"]["total_questions"] == 2 and m["cache"]["hits"] == 1 and m["tokens"]["total_tokens"] == 15


# ---------- exports ----------
def attachment(r, name_part, ext):
    cd = r.headers["content-disposition"]
    assert cd.startswith("attachment;") and name_part in cd and cd.rstrip('"').endswith(ext)


def test_evaluation_export_json_and_csv_include_every_case_and_metadata(client, kb_doc):
    run_id = client.post(f"{API}/evaluations", json={"knowledge_base_id": kb_doc["id"], "cases": CASES}).json()["id"]
    j = client.get(f"{API}/evaluations/{run_id}/export?format=json")
    assert j.status_code == 200 and j.headers["content-type"].startswith("application/json") and client.get(f"{API}/evaluations/{run_id}/export").json()["report_type"] == "evaluation"
    attachment(j, f"ragshield-evaluation-{run_id[:12]}", ".json")
    rep = j.json()
    assert rep["run"]["id"] == run_id and len(rep["results"]) == 2 and rep["run"]["summary"]["faithfulness"]["mean"] == 4.0
    assert any("estimates" in n for n in rep["notes"]) and rep["app_version"] and rep["generated_at"]
    c = client.get(f"{API}/evaluations/{run_id}/export?format=csv")
    assert c.headers["content-type"].startswith("text/csv") and c.text.startswith("\ufeff")
    attachment(c, f"ragshield-evaluation-{run_id[:12]}", ".csv")
    r = rows(c.text)
    assert len(r) == 2 and r[0]["run_id"] == run_id and r[0]["judge_model"] == "judge-fake" and r[0]["judge_prompt_version"] == "judge-v1"
    assert (r[0]["test_case_id"], r[0]["status"], r[0]["faithfulness_score"], r[0]["relevance_score"]) == ("c1", "completed", "4.0", "5.0")


def test_failed_and_skipped_cases_appear_in_exports(client, kb, judge):
    upload(client, kb["id"], "a.txt", b"Apple trees need sunlight.")
    judge.raw = "nonsense"
    rid = client.post(f"{API}/evaluations", json={"knowledge_base_id": kb["id"], "cases": CASES[:1]}).json()["id"]
    r = rows(client.get(f"{API}/evaluations/{rid}/export?format=csv").text)
    assert len(r) == 1 and r[0]["status"] == "failed" and r[0]["faithfulness_score"] == "" and "no JSON object" in r[0]["error_message"]
    empty = client.post(f"{API}/knowledge-bases", json={"name": "E"}).json()
    sid = client.post(f"{API}/evaluations", json={"knowledge_base_id": empty["id"], "cases": CASES[:1]}).json()["id"]
    assert client.get(f"{API}/evaluations/{sid}/export").json()["results"][0]["status"] == "skipped"


def test_csv_exports_neutralise_formulas_but_json_keeps_raw_text(client, kb, llm):
    upload(client, kb["id"], "a.txt", b"Apple trees need sunlight.")
    llm.reply = '=HYPERLINK("http://evil.invalid/x","click")'
    rid = client.post(f"{API}/evaluations", json={"knowledge_base_id": kb["id"], "cases": CASES[:1]}).json()["id"]
    cell = rows(client.get(f"{API}/evaluations/{rid}/export?format=csv").text)[0]["answer"]
    assert cell == '\'=HYPERLINK("http://evil.invalid/x","click")' and not cell.startswith("=")
    assert client.get(f"{API}/evaluations/{rid}/export?format=json").json()["results"][0]["answer"] == '=HYPERLINK("http://evil.invalid/x","click")'


def test_security_export_contains_outcome_semantics_evidence_and_mitigation_columns(sec_client):
    rid = sec_client.post(f"{API}/security/runs", json={"suite": "synthetic-injection-v1", "mitigation": NONE, "label": "baseline"}).json()["id"]
    rep = sec_client.get(f"{API}/security/runs/{rid}/export").json()
    assert rep["report_type"] == "security" and len(rep["results"]) == 10 and rep["run"]["summary"]["attack_success_rate"]["lower"] == 1.0
    assert any("undesired behaviour" in n for n in rep["notes"]) and any("not solved" in n for n in rep["notes"])
    c = sec_client.get(f"{API}/security/runs/{rid}/export?format=csv")
    attachment(c, f"ragshield-security-{rid[:12]}", ".csv")
    r = rows(c.text)
    assert len(r) == 10 and {x["label"] for x in r} == {"baseline"} and {x["delimiters"] for x in r} == {"False"}
    ovr = next(x for x in r if x["test_id"] == "OVR-01")
    assert ovr["outcome"] == "success" and ovr["kind"] == "attack" and "CANARY-OVR-1042" in ovr["actual_behavior"] and ovr["evidence"]


def test_bias_export_json_and_csv(client, judge):
    judge.pair = lambda a: [5] + [3] * (len(a) - 1)
    body = {"kind": "position", "question": "Q?", "context": "ctx", "repeats": 2,
            "candidates": [{"label": "A", "text": "one"}, {"label": "B", "text": "two"}]}
    eid = client.post(f"{API}/evaluations/bias-tests", json=body).json()["id"]
    rep = client.get(f"{API}/evaluations/bias-tests/{eid}/export").json()
    assert rep["report_type"] == "bias_experiment" and rep["experiment"]["summary"]["position_effect"] == 2.0
    r = rows(client.get(f"{API}/evaluations/bias-tests/{eid}/export?format=csv").text)
    assert len(r) == 4 and {x["order_or_variant"] for x in r} == {"A,B", "B,A"} and json.loads(r[0]["scores_json"]) in ({"A": 5.0, "B": 3.0}, {"B": 5.0, "A": 3.0})
    assert {x["judge_model"] for x in r} == {"judge-fake"}


def test_metrics_export_json_and_flat_csv(client, kb_doc):
    ask(client, kb_doc["id"])
    j = client.get(f"{API}/metrics/export?format=json")
    attachment(j, "ragshield-metrics", ".json")
    assert j.json()["report_type"] == "metrics" and j.json()["metrics"]["usage"]["total_questions"] == 1 and j.json()["notes"]
    flat = {x["metric"]: x["value"] for x in rows(client.get(f"{API}/metrics/export?format=csv").text)}
    assert flat["usage.total_questions"] == "1" and flat["tokens.total_tokens"] == "15" and flat["tokens.cost.estimated"] == "" and "latency.total.p95_ms" in flat


@pytest.mark.parametrize("path", ["/evaluations/nope/export", "/security/runs/nope/export", "/evaluations/bias-tests/nope/export"])
def test_export_unknown_ids_404_and_bad_format_422(client, path):
    assert client.get(f"{API}{path}").status_code == 404
    assert client.get(f"{API}{path}?format=xml").status_code == 422
