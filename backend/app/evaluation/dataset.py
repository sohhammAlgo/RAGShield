"""Evaluation datasets: JSON files in data/evaluation/. Names are matched against the directory listing only."""
import json
import logging
import re
from pathlib import Path

from app.core.errors import InvalidInput, NotFound

log = logging.getLogger(__name__)
NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _read(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = data["cases"]
    if not isinstance(cases, list) or not cases or len(cases) > 50:
        raise ValueError("cases must be a list of 1-50 items")
    for c in cases:
        if not (isinstance(c.get("id"), str) and isinstance(c.get("question"), str) and c["question"].strip()):
            raise ValueError("each case needs string 'id' and 'question'")
    return data


def list_datasets(directory: Path) -> list[dict]:
    out = []
    for path in sorted(directory.glob("*.json")) if directory.is_dir() else []:
        if not NAME_RE.match(path.stem):
            continue
        try:
            d = _read(path)
        except Exception:
            log.warning("skipping invalid dataset file %s", path.name)
            continue
        out.append({"name": path.stem, "description": str(d.get("description", "")), "case_count": len(d["cases"]),
                    "sample": bool(d.get("sample", False))})
    return out


def load_dataset(directory: Path, name: str) -> dict:
    if not NAME_RE.match(name):
        raise InvalidInput("Invalid dataset name.")
    if name not in {d["name"] for d in list_datasets(directory)}:
        raise NotFound(f"Dataset '{name}' not found.")
    return _read(directory / f"{name}.json")
