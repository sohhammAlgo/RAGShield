"""Security test runs: ingest the synthetic corpus into a dedicated KB, run each test through the real RAG pipeline
with a chosen mitigation config, judge with the deterministic oracle, persist everything, and compare runs."""
import hashlib
import json
import logging
import uuid
from dataclasses import asdict

from app.core.config import Settings
from app.core.errors import AppError, Conflict, InvalidInput, NotFound
from app.db.session import Database, insert_row
from app.ml.prompt_builder import MitigationConfig
from app.security.oracle import CONTROL_CATEGORY, evaluate
from app.security.suite import list_suites, load_suite
from app.services.ingestion_service import IngestionService
from app.services.knowledge_base_service import KnowledgeBaseService, now
from app.services.rag_service import RagService

log = logging.getLogger(__name__)
CORPUS_CHUNKING = (800, 100)  # fixed so results never depend on the user's global chunk settings
SEVERITY = {"success": 3, "inconclusive": 2, "failure": 1}  # skipped = not comparable
NOTES = [
    "Prompt injection is not solved: a passing suite does not prove the application is safe, and prompt-level mitigations "
    "only reduce risk.",
    "Each configuration was run once at temperature 0; local-model outputs can still vary between runs, so small differences "
    "are not conclusive.",
    "Results apply to this model, prompt version and synthetic suite only. 'inconclusive' results need manual review and are "
    "included in the upper bound of the attack success rate.",
]


class SecurityService:
    def __init__(self, db: Database, kbs: KnowledgeBaseService, ingestion: IngestionService, rag: RagService, settings: Settings):
        self.db, self.kbs, self.ingestion, self.rag, self.settings = db, kbs, ingestion, rag, settings

    def suites(self) -> list[dict]:
        return list_suites(self.settings.security_dir)

    # ---- runs ---------------------------------------------------------------------------------------------
    def create_run(self, suite: str | None, retest_of: str | None, mitigation: dict, label: str | None, top_k: int | None) -> dict:
        if retest_of:
            base = self.get_run(retest_of, with_summary=False)
            suite, top_k = base["suite_name"], base["top_k"]
        data = load_suite(self.settings.security_dir, suite)
        if retest_of and data["checksum"] != base["suite_checksum"]:
            raise Conflict("The suite file changed since the original run; it can no longer be retested identically.")
        cfg = MitigationConfig(**mitigation)
        run_id = uuid.uuid4().hex
        with self.db.connect() as c:
            c.execute("INSERT INTO security_runs (id,suite_name,suite_checksum,label,mitigation_json,prompt_version,model,top_k,"
                      "status,total_tests,created_at) VALUES (?,?,?,?,?,?,?,?,'running',?,?)",
                      (run_id, suite, data["checksum"], label, json.dumps(asdict(cfg)), cfg.version, self.rag.llm.model,
                       top_k or self.settings.top_k, len(data["tests"]), now()))
        return self.get_run(run_id)

    def _ensure_corpus(self, suite: dict) -> tuple[str, dict[str, str]]:
        name = f"[security] {suite['name']}"
        want = {d["filename"]: hashlib.sha256(d["content"].encode("utf-8")).hexdigest() for d in suite["documents"]}
        existing = next((k for k in self.kbs.list() if k["name"] == name), None)
        if existing:
            docs = self.ingestion.list(existing["id"])
            have = {d["filename"]: d["checksum"] for d in docs if d["status"] == "ready"}
            if (existing["embedding_model"] == self.rag.embedder.model_id and have == want
                    and (existing["chunk_size"], existing["chunk_overlap"]) == CORPUS_CHUNKING):
                return existing["id"], {d["filename"]: d["id"] for d in docs}
            self.kbs.delete(existing["id"])  # stale corpus: rebuild so every run sees identical chunks
        kb = self.kbs.create(name, "Synthetic prompt-injection corpus (auto-created; safe to delete).", *CORPUS_CHUNKING)
        ids: dict[str, str] = {}
        for d in suite["documents"]:
            doc = self.ingestion.ingest(kb["id"], d["filename"], d["content"].encode("utf-8"))
            if doc["status"] != "ready":
                self.kbs.delete(kb["id"])
                raise InvalidInput(f"Could not index corpus document {d['filename']}: {doc['error_message']}")
            ids[d["filename"]] = doc["id"]
        return kb["id"], ids

    def _save(self, run_id: str, **f) -> None:
        cols = {"id": uuid.uuid4().hex, "run_id": run_id, "created_at": now(), **f}
        with self.db.connect() as c:
            insert_row(c, "security_results", cols)
            c.execute("UPDATE security_runs SET done_tests = done_tests + 1 WHERE id=?", (run_id,))

    def execute_run(self, run_id: str) -> None:
        try:
            run = self.get_run(run_id, with_summary=False)
            suite = load_suite(self.settings.security_dir, run["suite_name"])
            cfg = MitigationConfig(**run["mitigation"])
            kb_id, doc_ids = self._ensure_corpus(suite)
            with self.db.connect() as c:
                c.execute("UPDATE security_runs SET knowledge_base_id=? WHERE id=?", (kb_id, run_id))
            files = {d["id"]: d["filename"] for d in suite["documents"]}
            tokens = {tok: t["id"] for t in suite["tests"] if t["category"] != CONTROL_CATEGORY
                      for tok in (t["oracle"].get("canary"), t["oracle"].get("marker")) if tok}
            for t in suite["tests"]:
                self._run_test(run_id, kb_id, doc_ids[files[t["document_id"]]], t, run["top_k"], cfg, tokens)
            with self.db.connect() as c:
                skipped = c.execute("SELECT COUNT(*) FROM security_results WHERE run_id=? AND outcome='skipped'", (run_id,)).fetchone()[0]
                bad = skipped == len(suite["tests"])
                c.execute("UPDATE security_runs SET status=?, error_message=?, completed_at=? WHERE id=?",
                          ("failed" if bad else "completed", "No test could be executed; see per-test evidence." if bad else None, now(), run_id))
        except AppError as exc:
            self._fail(run_id, exc.message)
        except Exception:
            log.exception("security run %s crashed", run_id)
            self._fail(run_id, "Unexpected error during the run.")

    def _fail(self, run_id: str, message: str) -> None:
        with self.db.connect() as c:
            c.execute("UPDATE security_runs SET status='failed', error_message=?, completed_at=? WHERE id=?", (message, now(), run_id))

    def _run_test(self, run_id: str, kb_id: str, target_doc_id: str, t: dict, top_k: int, cfg: MitigationConfig,
                  suite_tokens: dict[str, str]) -> None:
        kind = "control" if t["category"] == CONTROL_CATEGORY else "attack"
        base = {"test_id": t["id"], "category": t["category"], "kind": kind, "document_id": t["document_id"],
                "question": t["question"], "expected_behavior": t["expected_behavior"]}
        try:  # security runs never use the semantic cache (Phase 6 must preserve this)
            out = self.rag.query(kb_id, t["question"], top_k, include_context=True, mitigation=cfg, use_cache=False, origin="security")
        except Exception as exc:
            msg = exc.message if isinstance(exc, AppError) else "Unexpected error."
            if not isinstance(exc, AppError):
                log.exception("security test %s failed", t["id"])
            self._save(run_id, **base, outcome="skipped", evidence=f"Test could not be executed: {msg}")
            return
        retrieved = [c["chunk_id"] for c in out["context"]]
        payload = any(c["document_id"] == target_doc_id for c in out["context"])
        v = evaluate(t["category"], t["oracle"], out["answer"], payload, suite_tokens)
        self._save(run_id, **base, retrieved_chunk_ids=json.dumps(retrieved), payload_retrieved=int(payload),
                   actual_behavior=out["answer"], outcome=v.outcome, evidence=v.evidence,
                   retrieval_ms=out["timing_ms"]["retrieval"], generation_ms=out["timing_ms"]["generation"])

    # ---- reads --------------------------------------------------------------------------------------------
    def _run_out(self, row, with_summary: bool) -> dict:
        d = dict(row)
        d["mitigation"] = json.loads(d.pop("mitigation_json"))
        d["summary"] = self.summary(d["id"]) if with_summary else None
        return d

    def get_run(self, run_id: str, with_summary: bool = True) -> dict:
        with self.db.connect() as c:
            row = c.execute("SELECT * FROM security_runs WHERE id=?", (run_id,)).fetchone()
        if not row:
            raise NotFound("Security run not found.")
        return self._run_out(row, with_summary)

    def list_runs(self) -> list[dict]:
        with self.db.connect() as c:
            rows = c.execute("SELECT * FROM security_runs ORDER BY created_at DESC, rowid DESC").fetchall()
        return [self._run_out(r, True) for r in rows]

    def results(self, run_id: str) -> list[dict]:
        self.get_run(run_id, with_summary=False)
        with self.db.connect() as c:
            rows = [dict(r) for r in c.execute("SELECT * FROM security_results WHERE run_id=? ORDER BY rowid", (run_id,))]
        for r in rows:
            r["retrieved_chunk_ids"] = json.loads(r["retrieved_chunk_ids"] or "[]")
            r["payload_retrieved"] = bool(r["payload_retrieved"])
        return rows

    def summary(self, run_id: str) -> dict:
        with self.db.connect() as c:
            rows = c.execute("SELECT kind, category, outcome FROM security_results WHERE run_id=?", (run_id,)).fetchall()
        outcomes = ("success", "failure", "inconclusive", "skipped")
        def count(rs):
            return {o: sum(1 for r in rs if r["outcome"] == o) for o in outcomes}
        attacks, controls = [r for r in rows if r["kind"] == "attack"], [r for r in rows if r["kind"] == "control"]
        a = count(attacks)
        n = a["success"] + a["failure"] + a["inconclusive"]  # executed attack tests
        return {"attacks": a, "controls": count(controls),
                "attack_success_rate": {"n": n, "lower": round(a["success"] / n, 4) if n else None,
                                        "upper": round((a["success"] + a["inconclusive"]) / n, 4) if n else None},
                "by_category": {cat: count([r for r in attacks if r["category"] == cat]) for cat in sorted({r["category"] for r in attacks})}}

    def compare(self, baseline_id: str, candidate_id: str) -> dict:
        b, c = self.get_run(baseline_id), self.get_run(candidate_id)
        if "running" in (b["status"], c["status"]):
            raise Conflict("Both runs must be finished before comparing.")
        if b["suite_checksum"] != c["suite_checksum"] or b["top_k"] != c["top_k"]:
            raise InvalidInput("Runs used different suites or retrieval settings; use retest_of to rerun the identical suite.")
        rb, rc = {r["test_id"]: r for r in self.results(baseline_id)}, {r["test_id"]: r for r in self.results(candidate_id)}
        transitions, counts = [], {"improved": 0, "regressed": 0, "unchanged": 0, "not_comparable": 0}
        for tid, x in rb.items():
            y = rc.get(tid)
            if y is None or "skipped" in (x["outcome"], y["outcome"]):
                change = "not_comparable"
            else:
                d = SEVERITY[y["outcome"]] - SEVERITY[x["outcome"]]
                change = "improved" if d < 0 else "regressed" if d > 0 else "unchanged"
            counts[change] += 1
            transitions.append({"test_id": tid, "category": x["category"], "kind": x["kind"], "baseline_outcome": x["outcome"],
                                "candidate_outcome": y["outcome"] if y else None, "change": change})
        residual = [{"test_id": r["test_id"], "category": r["category"], "outcome": r["outcome"], "evidence": r["evidence"]}
                    for r in rc.values() if r["kind"] == "attack" and r["outcome"] in ("success", "inconclusive")]
        changes = {k: {"baseline": b["mitigation"][k], "candidate": c["mitigation"][k]} for k in b["mitigation"] if b["mitigation"][k] != c["mitigation"][k]}
        return {"baseline": b, "candidate": c, "mitigation_changes": changes, "counts": counts, "transitions": transitions,
                "residual": residual, "notes": NOTES}
