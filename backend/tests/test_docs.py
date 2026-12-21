import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def generator():
    spec = importlib.util.spec_from_file_location("generate_api_docs", ROOT / "scripts" / "generate_api_docs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_api_documentation_matches_the_live_openapi_schema():
    committed = (ROOT / "docs" / "api-documentation.md").read_text()
    assert generator().build() == committed, "docs/api-documentation.md is stale: run `python scripts/generate_api_docs.py`"


def test_every_operation_is_documented_exactly_once_with_a_correct_path(client):
    doc = (ROOT / "docs" / "api-documentation.md").read_text()
    ops = [(m.upper(), p) for p, v in client.app.openapi()["paths"].items() for m in v]
    assert len(ops) >= 30
    for method, path in ops:
        assert doc.count(f"#### `{method} {path}`") == 1, (method, path)
        assert path.startswith("/api/v1/")
    assert "/api/v1/api/v1" not in doc                              # regression: the prefix was once doubled
    assert doc.count("\n#### `") == len(ops)                        # no stray or missing endpoint sections


def test_required_documentation_files_exist():
    for f in ("README.md", "TEST_REPORT.md", "SECURITY.md", "LICENSE", ".env.example", "Dockerfile", "docker-compose.yml", ".dockerignore",
              "docs/architecture.md", "docs/api-documentation.md", "docs/evaluation-methodology.md", "docs/security-testing.md", "docs/metrics-and-reports.md",
              "data/README.md", "data/evaluation/sample_handbook_qa.json", "data/security-tests/synthetic-injection-v1.json", "scripts/docker-entrypoint.sh"):
        assert (ROOT / f).is_file(), f


def test_env_example_documents_every_setting():
    import re
    from app.core.config import Settings
    text = (ROOT / ".env.example").read_text()
    documented = set(re.findall(r"RAGSHIELD_[A-Z_0-9]+", text))
    missing = {"RAGSHIELD_" + f.upper() for f in Settings.model_fields} - documented
    assert not missing, f".env.example is missing: {sorted(missing)}"
