# Metrics and report exports

## Principle
Every dashboard figure is computed from rows recorded on this machine (`query_log`, `evaluation_*`, `security_*`). Empty data
shows `n/a`/0 counts and an empty state — never a placeholder number. There is no sample data in the dashboard.

## Definitions (`GET /api/v1/metrics/overview`)
| Metric | Definition |
|---|---|
| Total questions | queries with origin `query` (playground/API) |
| Total RAG runs | all recorded RAG executions, including `evaluation` and `security` origins |
| Cache hits / misses / hit rate | lookups actually performed (bypassed or disabled requests are not lookups); hit rate = hits / lookups, `null` when 0 |
| Retrieval latency | embedding + vector search, generated and no-context answers (cached answers excluded: only embedding happens) |
| Generation latency | LLM time, generated answers only |
| Total latency | wall time of every recorded answer; mean, p50, p95 (nearest-rank), max, and n |
| Tokens | prompt/completion tokens **reported by Ollama** for generated answers; judge calls and cached answers not included |
| Cost | shown only if **both** `RAGSHIELD_PRICING_INPUT_PER_1K` and `RAGSHIELD_PRICING_OUTPUT_PER_1K` are set; labelled hypothetical ("what these tokens would cost at the reference price"); local inference has no per-token charge |
| Evaluation distributions | pooled faithfulness/relevance scores of **completed** cases (1–5); failed/skipped counted separately; judge estimates, not ground truth |
| Security | latest completed run and per-run history; attack success rate as a range (confirmed … incl. inconclusive) |

Not measured: CPU/memory use, judge-call latency/tokens, energy. These are stated in the response `notes`.

## Exports
| Endpoint | Content |
|---|---|
| `GET /evaluations/{id}/export?format=json\|csv` | run metadata, summary, every case (completed, failed, skipped) with scores, rationales, errors, answer |
| `GET /security/runs/{id}/export?format=json\|csv` | run, mitigation flags, per-test outcome/evidence/expected/actual, outcome-semantics and "not solved" notes |
| `GET /evaluations/bias-tests/{id}/export?format=json\|csv` | experiment, every trial (order/variant, scores, rationale, errors) |
| `GET /metrics/export?format=json\|csv` | the overview (CSV = flat `metric,value` rows with dotted paths) |

JSON reports carry `report_type`, `app_version`, `generated_at` and `notes` (caveats). Responses are attachments
(`Content-Disposition`), CSV is UTF-8 with a BOM so Excel reads it correctly.

## CSV formula-injection protection
Exported text includes untrusted content (model answers, document-derived evidence). A cell starting with `=`, `+`, `-`, `@`,
tab or CR could execute as a formula in Excel/Sheets, so such **text** cells are prefixed with `'` in CSV. Numbers are untouched and
JSON exports keep the original text exactly. Tested with a model answer of `=HYPERLINK(...)`.
