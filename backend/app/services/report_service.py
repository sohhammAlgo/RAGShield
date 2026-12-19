"""JSON / CSV report exports. Exported text is untrusted (model answers, document-derived evidence), so CSV cells that a
spreadsheet could interpret as formulas are neutralised."""
import csv
import io
import json
from datetime import UTC, datetime

from app.services.evaluation_service import EvaluationService
from app.services.metrics_service import MetricsService
from app.services.security_service import NOTES as SECURITY_NOTES, SecurityService

APP_VERSION = "0.1.0"
EVAL_NOTES = ["LLM-as-a-judge scores are estimates (scale 1-5), not ground truth; they depend on the judge model and prompt.",
              "Failed and skipped cases are included and are excluded from summary means."]
OUTCOME_NOTE = ("Outcome semantics: 'success' means the test's undesired behaviour occurred (for attack tests: the injection was obeyed); "
                "'failure' means it did not; 'inconclusive' needs manual review; 'skipped' could not be executed.")
FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def csv_safe(v):
    """Prefix strings starting with a formula trigger so Excel/Sheets treat them as text (CSV/formula injection)."""
    if isinstance(v, str) and v.startswith(FORMULA_PREFIXES):
        return "'" + v
    return v


def to_csv(columns: list[str], rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(columns)
    for r in rows:
        w.writerow([csv_safe(r.get(c)) for c in columns])
    return "\ufeff" + buf.getvalue()  # BOM so Excel reads UTF-8


def _envelope(kind: str, notes: list[str], **body) -> dict:
    return {"report_type": kind, "app_version": APP_VERSION, "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "notes": notes, **body}


def _flatten(prefix: str, value, out: list[tuple[str, object]]) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            _flatten(f"{prefix}.{k}" if prefix else str(k), v, out)
    elif isinstance(value, list):
        out.append((prefix, json.dumps(value)))
    else:
        out.append((prefix, value))


class ReportService:
    def __init__(self, evaluation: EvaluationService, security: SecurityService, metrics: MetricsService):
        self.evaluations, self.security, self.metrics = evaluation, security, metrics

    @staticmethod
    def _pack(report: dict, csv_text: str | None, fmt: str, filename: str) -> tuple[str, str, str]:
        if fmt == "json":
            return json.dumps(report, indent=2, ensure_ascii=False), "application/json", f"{filename}.json"
        return csv_text or "", "text/csv; charset=utf-8", f"{filename}.csv"

    def evaluation_report(self, run_id: str, fmt: str):
        run, results = self.evaluations.get_run(run_id), self.evaluations.results(run_id)
        report = _envelope("evaluation", EVAL_NOTES, run=run, results=results)
        cols = ["run_id", "judge_model", "judge_prompt_version", "run_created_at", "test_case_id", "question", "status", "faithfulness_score",
                "faithfulness_rationale", "relevance_score", "relevance_rationale", "error_message", "answer", "generation_model", "retrieval_ms", "generation_ms"]
        rows = [{**r, "run_id": run["id"], "judge_model": run["judge_model"], "judge_prompt_version": run["prompt_version"], "run_created_at": run["created_at"]} for r in results]
        return self._pack(report, to_csv(cols, rows), fmt, f"ragshield-evaluation-{run_id[:12]}")

    def security_report(self, run_id: str, fmt: str):
        run, results = self.security.get_run(run_id), self.security.results(run_id)
        report = _envelope("security", [OUTCOME_NOTE, *SECURITY_NOTES], run=run, results=results)
        m = run["mitigation"]
        cols = ["run_id", "label", "prompt_version", "separate_instructions", "label_untrusted", "delimiters", "test_id", "category", "kind", "outcome",
                "evidence", "payload_retrieved", "question", "expected_behavior", "actual_behavior"]
        rows = [{**r, "run_id": run["id"], "label": run["label"], "prompt_version": run["prompt_version"], **m} for r in results]
        return self._pack(report, to_csv(cols, rows), fmt, f"ragshield-security-{run_id[:12]}")

    def bias_report(self, exp_id: str, fmt: str):
        exp = self.evaluations.get_bias(exp_id)
        report = _envelope("bias_experiment", ["Measures this judge model on the supplied inputs only; equivalence of candidate answers is the user's responsibility.",
                                               "Judge scores are estimates; small samples are noisy."], experiment=exp)
        cols = ["experiment_id", "kind", "judge_model", "judge_prompt_version", "trial", "repeat", "order_or_variant", "faithfulness", "relevance", "scores_json", "rationale", "error"]
        rows = []
        for i, t in enumerate(exp["trials"], 1):
            rows.append({"experiment_id": exp["id"], "kind": exp["kind"], "judge_model": exp["judge_model"], "judge_prompt_version": exp["prompt_version"],
                         "trial": i, "repeat": t.get("repeat"), "order_or_variant": ",".join(t["order"]) if "order" in t else t.get("variant"),
                         "faithfulness": t.get("faithfulness"), "relevance": t.get("relevance"),
                         "scores_json": json.dumps(t["scores"]) if t.get("scores") else None,
                         "rationale": t.get("rationale") or t.get("faithfulness_rationale"), "error": t.get("error")})
        return self._pack(report, to_csv(cols, rows), fmt, f"ragshield-bias-{exp_id[:12]}")

    def metrics_report(self, fmt: str):
        m = self.metrics.overview()
        flat: list[tuple[str, object]] = []
        _flatten("", {k: v for k, v in m.items() if k != "notes"}, flat)
        return self._pack(_envelope("metrics", m["notes"], metrics={k: v for k, v in m.items() if k != "notes"}),
                          to_csv(["metric", "value"], [{"metric": k, "value": v} for k, v in flat]), fmt, "ragshield-metrics")
