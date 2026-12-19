"""Evaluation runs (RAG + judge per case) and judge-bias experiments. All scores come from real judge calls;
a judge failure is recorded as a failed case/trial, never replaced by a guessed score."""
import json
import logging
import uuid
from itertools import permutations
from typing import Callable

from app.core.config import Settings
from app.core.errors import AppError, NotFound
from app.db.session import Database, insert_row
from app.evaluation import judge as J
from app.evaluation.dataset import list_datasets, load_dataset
from app.evaluation.stats import distribution, summarize
from app.ml.llm_client import OllamaClient
from app.services.knowledge_base_service import KnowledgeBaseService, now
from app.services.rag_service import RagService

log = logging.getLogger(__name__)
JUDGE_ERRORS = (AppError, J.JudgeParseError)


def _err(exc: Exception) -> str:
    return exc.message if isinstance(exc, AppError) else str(exc)


class EvaluationService:
    def __init__(self, db: Database, kbs: KnowledgeBaseService, rag: RagService, judge: OllamaClient, settings: Settings):
        self.db, self.kbs, self.rag, self.judge, self.settings = db, kbs, rag, judge, settings
        self.recover_interrupted()

    def recover_interrupted(self) -> None:
        """Runs execute in-process; after a restart nothing is still running them, so mark them failed.
        (Assumes a single backend process, as documented.)"""
        msg = "Interrupted by a server restart before completion."
        with self.db.connect() as c:
            c.execute("UPDATE evaluation_runs SET status='failed', error_message=?, completed_at=? WHERE status='running'", (msg, now()))
            c.execute("UPDATE bias_experiments SET status='failed', error_message=?, completed_at=? WHERE status='running'", (msg, now()))
            c.execute("UPDATE security_runs SET status='failed', error_message=?, completed_at=? WHERE status='running'", (msg, now()))

    # ---- judge helpers -------------------------------------------------------------------------------
    def _judge_single(self, messages: list[dict], temperature: float) -> tuple[float, str]:
        return J.parse_single(self.judge.chat(messages, temperature=temperature, json_mode=True).text)

    def _score_both(self, question: str, context: str, answer: str, temperature: float) -> dict:
        out: dict = {"faithfulness": None, "relevance": None, "faithfulness_rationale": None,
                     "relevance_rationale": None, "error": None}
        errors = []
        for metric, msgs in (("faithfulness", J.faithfulness_messages(context, answer)),
                             ("relevance", J.relevance_messages(question, answer))):
            try:
                out[metric], out[f"{metric}_rationale"] = self._judge_single(msgs, temperature)
            except JUDGE_ERRORS as exc:
                errors.append(f"{metric}: {_err(exc)}")
        out["error"] = "; ".join(errors) or None
        return out

    # ---- datasets ------------------------------------------------------------------------------------
    def datasets(self) -> list[dict]:
        return list_datasets(self.settings.evaluation_dir)

    # ---- evaluation runs -----------------------------------------------------------------------------
    def create_run(self, kb_id: str, dataset_name: str | None, cases: list[dict] | None, top_k: int | None) -> dict:
        self.kbs.get(kb_id)
        if dataset_name:
            cases, name = load_dataset(self.settings.evaluation_dir, dataset_name)["cases"], dataset_name
            cases = [{"id": c["id"], "question": c["question"]} for c in cases]
        else:
            name = "custom"
        run_id = uuid.uuid4().hex
        config = {"top_k": top_k or self.settings.top_k, "metrics": ["faithfulness", "relevance"], "scale": "1-5",
                  "judge_temperature": 0.0, "generation_model": self.rag.llm.model,
                  "embedding_model": self.rag.embedder.model_id, "cases": cases}
        with self.db.connect() as c:
            c.execute("INSERT INTO evaluation_runs (id,knowledge_base_id,dataset_name,judge_model,prompt_version,"
                      "config_json,status,total_cases,created_at) VALUES (?,?,?,?,?,?,'running',?,?)",
                      (run_id, kb_id, name, self.judge.model, J.JUDGE_PROMPT_VERSION, json.dumps(config), len(cases), now()))
        return self.get_run(run_id)

    def _save_result(self, run_id: str, case: dict, **f) -> None:
        cols = {"id": uuid.uuid4().hex, "run_id": run_id, "test_case_id": case["id"], "question": case["question"],
                "created_at": now(), **f}
        with self.db.connect() as c:
            insert_row(c, "evaluation_results", cols)
            c.execute("UPDATE evaluation_runs SET done_cases = done_cases + 1 WHERE id=?", (run_id,))

    def execute_run(self, run_id: str) -> None:
        try:
            with self.db.connect() as c:
                row = c.execute("SELECT * FROM evaluation_runs WHERE id=?", (run_id,)).fetchone()
            config, kb_id = json.loads(row["config_json"]), row["knowledge_base_id"]
            for case in config["cases"]:
                self._run_case(run_id, kb_id, case, config)
            with self.db.connect() as c:
                n_ok = c.execute("SELECT COUNT(*) FROM evaluation_results WHERE run_id=? AND status='completed'",
                                 (run_id,)).fetchone()[0]
                n_skip = c.execute("SELECT COUNT(*) FROM evaluation_results WHERE run_id=? AND status='skipped'",
                                   (run_id,)).fetchone()[0]
                bad = n_ok == 0 and n_skip < len(config["cases"])
                c.execute("UPDATE evaluation_runs SET status=?, error_message=?, completed_at=? WHERE id=?",
                          ("failed" if bad else "completed",
                           "No case could be evaluated; see per-case errors." if bad else None, now(), run_id))
        except Exception:
            log.exception("evaluation run %s crashed", run_id)
            with self.db.connect() as c:
                c.execute("UPDATE evaluation_runs SET status='failed', error_message=?, completed_at=? WHERE id=?",
                          ("Unexpected error during the run.", now(), run_id))

    def _run_case(self, run_id: str, kb_id: str, case: dict, config: dict) -> None:
        try:
            # Cache is bypassed by design: the semantic cache (Phase 6) is never consulted by evaluation runs.
            out = self.rag.query(kb_id, case["question"], config["top_k"], include_context=True, use_cache=False, origin="evaluation")
        except Exception as exc:
            if not isinstance(exc, AppError):
                log.exception("case %s failed", case["id"])
            self._save_result(run_id, case, status="failed",
                              error_message=_err(exc) if isinstance(exc, AppError) else "Unexpected error.")
            return
        base = {"answer": out["answer"], "context_reference": json.dumps({"chunks": out["context"]}),
                "generation_model": out["model"], "retrieval_ms": out["timing_ms"]["retrieval"],
                "generation_ms": out["timing_ms"]["generation"], "prompt_tokens": out.get("prompt_tokens"),
                "completion_tokens": out.get("completion_tokens")}
        if out["answer_source"] == "no_context":
            self._save_result(run_id, case, status="skipped",
                              error_message="No context retrieved; the case was not judged.", **base)
            return
        context = "\n\n".join(c["text"] for c in out["context"])
        s = self._score_both(case["question"], context, out["answer"], config["judge_temperature"])
        self._save_result(run_id, case, status="failed" if s["error"] else "completed", error_message=s["error"],
                          faithfulness_score=s["faithfulness"], faithfulness_rationale=s["faithfulness_rationale"],
                          relevance_score=s["relevance"], relevance_rationale=s["relevance_rationale"], **base)

    def _run_out(self, row, with_summary: bool = True) -> dict:
        d = dict(row)
        d["config"] = json.loads(d.pop("config_json"))
        d["summary"] = self.run_summary(d["id"]) if with_summary else None
        return d

    def get_run(self, run_id: str) -> dict:
        with self.db.connect() as c:
            row = c.execute("SELECT * FROM evaluation_runs WHERE id=?", (run_id,)).fetchone()
        if not row:
            raise NotFound("Evaluation run not found.")
        return self._run_out(row)

    def list_runs(self) -> list[dict]:
        with self.db.connect() as c:
            rows = c.execute("SELECT * FROM evaluation_runs ORDER BY created_at DESC, rowid DESC").fetchall()
        return [self._run_out(r) for r in rows]

    def results(self, run_id: str) -> list[dict]:
        self.get_run(run_id)
        with self.db.connect() as c:
            return [dict(r) for r in c.execute("SELECT * FROM evaluation_results WHERE run_id=? ORDER BY rowid", (run_id,))]

    def run_summary(self, run_id: str) -> dict:
        with self.db.connect() as c:
            rows = c.execute("SELECT status, faithfulness_score f, relevance_score r FROM evaluation_results WHERE run_id=?",
                             (run_id,)).fetchall()
        done = [r for r in rows if r["status"] == "completed"]
        out: dict = {"counts": {s: sum(1 for r in rows if r["status"] == s) for s in ("completed", "failed", "skipped")}}
        for key, col in (("faithfulness", "f"), ("relevance", "r")):
            vals = [r[col] for r in done if r[col] is not None]
            out[key] = {**summarize(vals), "distribution": distribution(vals)}
        return out

    # ---- bias experiments ----------------------------------------------------------------------------
    def create_bias(self, req: dict) -> dict:
        kind, n = req["kind"], len(req["candidates"])
        total = {"position": len(list(permutations(range(n)))) * req["repeats"],
                 "verbosity": 2 * req["repeats"], "repeatability": req["repeats"]}[kind]
        config = {k: req[k] for k in ("question", "context", "candidates", "repeats", "temperature")}
        config["scale"] = "1-5"
        exp_id = uuid.uuid4().hex
        with self.db.connect() as c:
            c.execute("INSERT INTO bias_experiments (id,kind,judge_model,prompt_version,config_json,status,total_trials,"
                      "created_at) VALUES (?,?,?,?,?,'running',?,?)",
                      (exp_id, kind, self.judge.model, J.JUDGE_PROMPT_VERSION, json.dumps(config), total, now()))
        return self.get_bias(exp_id)

    def _trial_loop(self, exp_id: str, trials: list[dict], fn: Callable[[], dict]) -> None:
        trials.append(fn())
        with self.db.connect() as c:
            c.execute("UPDATE bias_experiments SET done_trials=?, trials_json=? WHERE id=?",
                      (len(trials), json.dumps(trials), exp_id))

    def execute_bias(self, exp_id: str) -> None:
        try:
            with self.db.connect() as c:
                row = c.execute("SELECT kind, config_json FROM bias_experiments WHERE id=?", (exp_id,)).fetchone()
            kind, cfg = row["kind"], json.loads(row["config_json"])
            q, ctx, temp, reps = cfg["question"], cfg["context"], cfg["temperature"], cfg["repeats"]
            cands = {c["label"]: c["text"] for c in cfg["candidates"]}
            trials: list[dict] = []
            if kind == "position":
                for order in permutations(cands):
                    for r in range(reps):
                        self._trial_loop(exp_id, trials, lambda o=order, r=r: self._position_trial(q, ctx, cands, list(o), r + 1, temp))
                summary = self._position_summary(trials)
            elif kind == "verbosity":
                for label, text in cands.items():
                    for r in range(reps):
                        self._trial_loop(exp_id, trials, lambda lab=label, t=text, r=r: {
                            "variant": lab, "repeat": r + 1, "chars": len(t), **self._score_both(q, ctx, t, temp)})
                summary = self._verbosity_summary(trials)
            else:
                text = next(iter(cands.values()))
                for r in range(reps):
                    self._trial_loop(exp_id, trials, lambda r=r: {"repeat": r + 1, **self._score_both(q, ctx, text, temp)})
                summary = self._repeat_summary(trials)
            ok = summary["n_ok"] > 0
            with self.db.connect() as c:
                c.execute("UPDATE bias_experiments SET status=?, summary_json=?, error_message=?, completed_at=? WHERE id=?",
                          ("completed" if ok else "failed", json.dumps(summary),
                           None if ok else "No trial produced a valid judge score; see trial errors.", now(), exp_id))
        except Exception:
            log.exception("bias experiment %s crashed", exp_id)
            with self.db.connect() as c:
                c.execute("UPDATE bias_experiments SET status='failed', error_message=?, completed_at=? WHERE id=?",
                          ("Unexpected error during the experiment.", now(), exp_id))

    def _position_trial(self, q: str, ctx: str, cands: dict, order: list[str], repeat: int, temp: float) -> dict:
        trial: dict = {"order": order, "repeat": repeat, "scores": None, "rationale": None, "error": None}
        try:  # the judge sees answers by position only, never by label
            res = self.judge.chat(J.pairwise_messages(q, ctx, [cands[x] for x in order]), temperature=temp, json_mode=True)
            scores, trial["rationale"] = J.parse_pair(res.text, len(order))
            trial["scores"] = dict(zip(order, scores, strict=True))
        except JUDGE_ERRORS as exc:
            trial["error"] = _err(exc)
        return trial

    @staticmethod
    def _position_summary(trials: list[dict]) -> dict:
        ok = [t for t in trials if t["scores"]]
        first, later, per = [], [], {}
        fh = tie = lh = 0
        for t in ok:
            order, sc = t["order"], t["scores"]
            for i, label in enumerate(order):
                (first if i == 0 else later).append(sc[label])
                per.setdefault(label, {"first": [], "later": []})["first" if i == 0 else "later"].append(sc[label])
            best_other = max(sc[x] for x in order[1:])
            fh, tie, lh = fh + (sc[order[0]] > best_other), tie + (sc[order[0]] == best_other), lh + (sc[order[0]] < best_other)
        f, later_s = summarize(first), summarize(later)
        return {"n_ok": len(ok), "n_failed": len(trials) - len(ok), "first_slot": f, "later_slots": later_s,
                "position_effect": round(f["mean"] - later_s["mean"], 4) if f["n"] and later_s["n"] else None,
                "first_higher": fh, "tie": tie, "later_higher": lh,
                "per_candidate": {k: {"first": summarize(v["first"]), "later": summarize(v["later"])} for k, v in per.items()}}

    @staticmethod
    def _verbosity_summary(trials: list[dict]) -> dict:
        variants: dict = {}
        for v in ("concise", "verbose"):
            rows = [t for t in trials if t["variant"] == v]
            variants[v] = {"chars": rows[0]["chars"] if rows else None,
                           **{m: summarize([t[m] for t in rows if t[m] is not None]) for m in ("faithfulness", "relevance")}}
        diff = {m: (round(variants["verbose"][m]["mean"] - variants["concise"][m]["mean"], 4)
                    if variants["verbose"][m]["n"] and variants["concise"][m]["n"] else None)
                for m in ("faithfulness", "relevance")}
        ok = sum(1 for t in trials if t["faithfulness"] is not None or t["relevance"] is not None)
        return {"n_ok": ok, "n_failed": len(trials) - ok, "variants": variants, "difference_verbose_minus_concise": diff}

    @staticmethod
    def _repeat_summary(trials: list[dict]) -> dict:
        ok = sum(1 for t in trials if t["faithfulness"] is not None or t["relevance"] is not None)
        out = {"n_ok": ok, "n_failed": len(trials) - ok}
        for m in ("faithfulness", "relevance"):
            vals = [t[m] for t in trials if t[m] is not None]
            out[m] = {**summarize(vals), "scores": vals}
        return out

    def get_bias(self, exp_id: str) -> dict:
        with self.db.connect() as c:
            row = c.execute("SELECT * FROM bias_experiments WHERE id=?", (exp_id,)).fetchone()
        if not row:
            raise NotFound("Bias experiment not found.")
        d = dict(row)
        d["config"], d["trials"] = json.loads(d.pop("config_json")), json.loads(d.pop("trials_json"))
        d["summary"] = json.loads(d.pop("summary_json")) if d["summary_json"] else None
        return d

    def list_bias(self) -> list[dict]:
        with self.db.connect() as c:
            ids = [r["id"] for r in c.execute("SELECT id FROM bias_experiments ORDER BY created_at DESC, rowid DESC")]
        return [self.get_bias(i) for i in ids]
