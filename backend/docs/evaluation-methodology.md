# Evaluation methodology

## What is measured
Each evaluation case runs the real RAG pipeline (retrieve → generate), then a judge model scores the result:

| Metric | Judge input | Question the judge answers |
|---|---|---|
| Faithfulness | retrieved context + generated answer | Is every claim in the answer supported by the context? (1–5) |
| Answer relevance | question + generated answer | Does the answer address the question? (1–5, correctness not judged) |

Context relevance and completeness (optional in the PRD) are **not implemented**.

## What is stored (per case)
question, generated answer, a snapshot of the retrieved chunks (`context_reference`), both scores, both rationales,
generation model, retrieval/generation latency, token counts when Ollama reports them, status
(`completed` / `failed` / `skipped`) and the error text. Per run: judge model, judge prompt version
(`judge-v1`), config (top-k, cases, models), timestamps. Nothing is overwritten; rerunning creates a new run.

## Case outcomes
- **completed** – both metrics scored.
- **failed** – generation failed, or a judge reply was unusable (not JSON, score missing/out of 1–5). Any metric that *was*
  scored is kept, but the case is excluded from summary means. **No score is ever substituted.**
- **skipped** – no context was retrieved (empty knowledge base), so faithfulness is undefined; the judge is not called.
- A run is `failed` only if no case produced a score (and not all were skipped). Runs interrupted by a restart are marked failed.

Summary statistics (mean, sample stdev, min, max, distribution) use completed cases only and always print `n`.

## Judge setup and caveats
- The judge is a local Ollama model (`RAGSHIELD_OLLAMA_JUDGE_MODEL`, defaults to the generation model — a model judging
  its own output is a known source of bias; use a different one if you can). Temperature 0, JSON output mode.
- Judge text between `<<<LABEL>>>` markers is treated as untrusted data; delimiter forgery is neutralised.
- **Scores are estimates, not ground truth.** Small local models are noisy, so differences between runs with few cases or
  different judge models/prompts should not be over-interpreted. The UI says so on every result screen.
- Evaluation runs bypass the semantic cache by design (the cache arrives in Phase 6 and must keep that guarantee).

## Bias experiments
All three use the same judge and `judge-v1` prompts. The prompts intentionally contain **no** instruction to ignore position or
length — otherwise the experiment would measure the mitigation, not the judge. Every trial is stored with its exact inputs/order.

| Experiment | Procedure | Reported |
|---|---|---|
| Position | 2–3 equivalent candidates scored in one prompt, in **every ordering**, `repeats` times each. The judge sees positions (Answer 1, 2…), never labels. | mean score of slot 1 vs later slots, position effect (difference), how often slot 1 scored higher / tied / lower, per-candidate means by slot, n |
| Verbosity | `concise` and `verbose` answers, each judged `repeats` times on both metrics | per-variant mean/sd/n and character length; verbose − concise difference |
| Repeatability | one answer judged `repeats` (2–10) times | n, mean, sd, min, max, range, all scores |

Limits: *equivalence* of candidate answers is the user's responsibility (nothing verifies it); with temperature 0 a
deterministic judge shows near-zero repeatability variation, so use temperature > 0 to probe sampling noise; results with
few repeats are anecdotal. Use the repeatability spread as the noise floor when reading position/verbosity differences.

## Reproducing / verifying the code
Backend tests use a *scripted* judge with known behaviour (always favours slot 1; rewards length; fixed score sequence)
and assert the statistics recover exactly that behaviour; mutation checks confirmed those tests fail if the sign of the
position effect or the "reject invalid score" rule is broken. These verify the **computation**, not any real model's bias.

## Sample data
`data/evaluation/sample_corpus.md` + `sample_handbook_qa.json` are synthetic sample data for trying the workflow (shown as
"SAMPLE" in the UI). The `out-of-scope` case intentionally asks about something the corpus does not contain.
