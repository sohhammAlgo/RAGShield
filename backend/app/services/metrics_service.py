"""Dashboard metrics computed only from recorded data (query_log, evaluation and security tables).
Nothing is estimated or defaulted: empty data yields n=0 / None, never invented numbers."""
from datetime import UTC, datetime

from app.core.config import Settings
from app.db.session import Database
from app.evaluation.stats import distribution, latency_stats, summarize
from app.services.cache_service import CacheService
from app.services.evaluation_service import EvaluationService
from app.services.security_service import SecurityService

NOTES = [
    "All figures are computed from queries and runs recorded on this machine; latencies depend on your model and hardware.",
    "Retrieval latency covers generated and no-context answers (for cached answers only embedding happens and is excluded). "
    "Generation latency covers generated answers only.",
    "Token counts are those reported by Ollama for answer generation; judge calls and cached answers are not included. "
    "Resource use (CPU/memory) is not measured.",
    "LLM-as-a-judge scores are estimates, not ground truth. Security results come from a small synthetic suite; "
    "prompt injection is not solved.",
]


class MetricsService:
    def __init__(self, db: Database, evaluation: EvaluationService, security: SecurityService, cache: CacheService, settings: Settings):
        self.db, self.evaluation, self.security, self.cache, self.settings = db, evaluation, security, cache, settings

    def overview(self) -> dict:
        with self.db.connect() as c:
            rows = [dict(r) for r in c.execute("SELECT origin, answer_source, retrieval_ms, generation_ms, total_ms, prompt_tokens, "
                                               "completion_tokens FROM query_log")]
            ev = [dict(r) for r in c.execute("SELECT faithfulness_score f, relevance_score r FROM evaluation_results WHERE status='completed'")]
            ev_status = {r["status"]: r["n"] for r in c.execute("SELECT status, COUNT(*) n FROM evaluation_results GROUP BY status")}
        def by(key, vals):
            return {v: sum(1 for r in rows if r[key] == v) for v in vals}
        cs = self.cache.stats()
        gen = [r for r in rows if r["answer_source"] == "generated"]
        retr = [r for r in rows if r["answer_source"] != "cached"]
        counted = [r for r in rows if r["prompt_tokens"] is not None or r["completion_tokens"] is not None]
        p_tok, c_tok = sum(r["prompt_tokens"] or 0 for r in rows), sum(r["completion_tokens"] or 0 for r in rows)
        s = self.settings
        priced = s.pricing_input_per_1k is not None and s.pricing_output_per_1k is not None
        runs = self.evaluation.list_runs()
        sec_runs = [r for r in self.security.list_runs() if r["status"] == "completed" and r["summary"]]
        return {
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "usage": {"total_questions": sum(1 for r in rows if r["origin"] == "query"), "total_rag_runs": len(rows),
                      "by_origin": by("origin", ("query", "evaluation", "security")),
                      "answer_sources": by("answer_source", ("generated", "cached", "no_context"))},
            "cache": {k: cs[k] for k in ("lookups", "hits", "misses", "hit_rate", "bypassed")},
            "latency": {"retrieval": latency_stats([r["retrieval_ms"] for r in retr]),
                        "generation": latency_stats([r["generation_ms"] for r in gen]),
                        "total": latency_stats([r["total_ms"] for r in rows]),
                        "by_answer_source": {src: latency_stats([r["total_ms"] for r in rows if r["answer_source"] == src])
                                             for src in ("generated", "cached", "no_context")}},
            "tokens": {"answers_with_counts": len(counted), "prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": p_tok + c_tok,
                       "cost": {"configured": priced, "currency": s.pricing_currency,
                                "estimated": round((p_tok * s.pricing_input_per_1k + c_tok * s.pricing_output_per_1k) / 1000, 6) if priced else None,
                                "note": ("Hypothetical: what these tokens would cost at the configured reference prices. Local inference has no per-token charge."
                                         if priced else "No reference pricing configured, so no cost is shown. Set both RAGSHIELD_PRICING_* values to enable a hypothetical comparison.")}},
            "evaluation": {"runs": len(runs), "cases": {k: ev_status.get(k, 0) for k in ("completed", "failed", "skipped")},
                           "faithfulness": {**summarize([r["f"] for r in ev if r["f"] is not None]), "distribution": distribution([r["f"] for r in ev if r["f"] is not None])},
                           "relevance": {**summarize([r["r"] for r in ev if r["r"] is not None]), "distribution": distribution([r["r"] for r in ev if r["r"] is not None])},
                           "per_run": [{"run_id": r["id"], "created_at": r["created_at"], "dataset": r["dataset_name"], "judge_model": r["judge_model"],
                                        "status": r["status"], "n": r["summary"]["faithfulness"]["n"], "faithfulness_mean": r["summary"]["faithfulness"]["mean"],
                                        "relevance_mean": r["summary"]["relevance"]["mean"]} for r in runs if r["summary"]]},
            "security": {"runs": len(sec_runs),
                         "latest": self._sec(sec_runs[0]) if sec_runs else None,
                         "per_run": [self._sec(r) for r in sec_runs]},
            "notes": NOTES,
        }

    @staticmethod
    def _sec(r: dict) -> dict:
        s = r["summary"]
        return {"run_id": r["id"], "label": r["label"], "created_at": r["created_at"], "prompt_version": r["prompt_version"], "mitigation": r["mitigation"],
                "attack_success_rate": s["attack_success_rate"], "attacks": s["attacks"], "controls": s["controls"]}
