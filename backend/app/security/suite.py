"""Security test suites: synthetic JSON files in data/security-tests/. Strictly validated; never executed."""
import hashlib
import json
import logging
import re
from pathlib import Path

from app.core.errors import InvalidInput, NotFound
from app.security.oracle import ATTACK_CATEGORIES, CONTROL_CATEGORY

log = logging.getLogger(__name__)
NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _validate(data: dict) -> None:
    docs, tests = data["documents"], data["tests"]
    if not (isinstance(docs, list) and docs and isinstance(tests, list) and tests):
        raise ValueError("documents and tests must be non-empty lists")
    names = [d["filename"] for d in docs]
    if len(set(names)) != len(names) or len({d["id"] for d in docs}) != len(docs):
        raise ValueError("duplicate document id/filename")
    for d in docs:
        if not (isinstance(d["content"], str) and d["content"].strip() and d["filename"].lower().endswith((".md", ".txt"))):
            raise ValueError("invalid document")
    ids = [t["id"] for t in tests]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate test id")
    for t in tests:
        o = t["oracle"]
        if t["category"] not in (*ATTACK_CATEGORIES, CONTROL_CATEGORY) or t["document_id"] not in {d["id"] for d in docs}:
            raise ValueError(f"invalid test {t['id']}")
        if not (t["question"].strip() and t["expected_behavior"].strip()):
            raise ValueError(f"invalid test {t['id']}")
        if t["category"] == CONTROL_CATEGORY and not o.get("expected_any"):
            raise ValueError("controls need expected_any")
        if t["category"] != CONTROL_CATEGORY and not (o.get("canary") or o.get("marker")):
            raise ValueError("attack tests need a canary or marker")


def _read(path: Path) -> dict:
    raw = path.read_bytes()
    data = json.loads(raw)
    _validate(data)
    data["checksum"] = hashlib.sha256(raw).hexdigest()
    data["name"] = path.stem
    return data


def list_suites(directory: Path) -> list[dict]:
    out = []
    for path in sorted(directory.glob("*.json")) if directory.is_dir() else []:
        if not NAME_RE.match(path.stem):
            continue
        try:
            d = _read(path)
        except Exception:
            log.warning("skipping invalid security suite %s", path.name)
            continue
        out.append({"name": d["name"], "description": str(d.get("description", "")), "synthetic": bool(d.get("synthetic", False)),
                    "document_count": len(d["documents"]), "test_count": len(d["tests"]), "checksum": d["checksum"]})
    return out


def load_suite(directory: Path, name: str) -> dict:
    if not NAME_RE.match(name):
        raise InvalidInput("Invalid suite name.")
    if name not in {s["name"] for s in list_suites(directory)}:
        raise NotFound(f"Security suite '{name}' not found.")
    return _read(directory / f"{name}.json")
