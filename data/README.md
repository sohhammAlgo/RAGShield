# data/

Created automatically on backend start (`Settings.ensure_dirs`); nothing here needs manual setup.

| Path | Contents | In git / archive |
|---|---|---|
| `evaluation/` | evaluation datasets (`*.json`) + `sample_corpus.md` (synthetic SAMPLE data) | **yes** (small fixtures) |
| `security-tests/` | synthetic prompt-injection suite (`synthetic-injection-v1.json`) | **yes** |
| `uploads/<kb_id>/` | uploaded files under server-generated names | no (generated) |
| `chroma/` | ChromaDB persistence | no (generated) |
| `ragshield.db` | SQLite metadata, runs, query log | no (generated) |
| `hf-cache/` | Hugging Face model cache (Docker only; local runs use `~/.cache/huggingface`) | no (generated) |

Initialise with nothing: start the backend. To reset, stop it and delete `uploads/`, `chroma/` and `ragshield.db` (keep `evaluation/` and `security-tests/`).
In Docker these directories live in the `ragshield-data` volume; the sample dataset and suite are seeded into it on first start (existing files are never overwritten — edits survive upgrades).
To add your own dataset: `{"description": "...", "cases": [{"id": "q1", "question": "..."}]}` in `evaluation/`. Security suites follow `docs/security-testing.md`.
