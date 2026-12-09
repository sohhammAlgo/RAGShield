"""SQLite access (stdlib sqlite3, foreign keys enforced, one connection per unit of work)."""
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS knowledge_bases (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT,
    embedding_model TEXT NOT NULL,
    chunk_size INTEGER NOT NULL,
    chunk_overlap INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    knowledge_base_id TEXT NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    stored_path TEXT NOT NULL,
    content_type TEXT NOT NULL,
    file_size INTEGER NOT NULL,
    checksum TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending','processing','ready','failed')),
    error_message TEXT,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    UNIQUE (knowledge_base_id, checksum)
);

CREATE TABLE IF NOT EXISTS evaluation_runs (
    id TEXT PRIMARY KEY,
    knowledge_base_id TEXT NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
    dataset_name TEXT NOT NULL,
    judge_model TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    config_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('running','completed','failed')),
    total_cases INTEGER NOT NULL,
    done_cases INTEGER NOT NULL DEFAULT 0,
    error_message TEXT,
    created_at TEXT NOT NULL,
    completed_at TEXT
);
CREATE TABLE IF NOT EXISTS evaluation_results (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES evaluation_runs(id) ON DELETE CASCADE,
    test_case_id TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT,
    context_reference TEXT,
    status TEXT NOT NULL CHECK (status IN ('completed','failed','skipped')),
    error_message TEXT,
    faithfulness_score REAL,
    faithfulness_rationale TEXT,
    relevance_score REAL,
    relevance_rationale TEXT,
    generation_model TEXT,
    retrieval_ms REAL,
    generation_ms REAL,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS bias_experiments (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL CHECK (kind IN ('position','verbosity','repeatability')),
    judge_model TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    config_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('running','completed','failed')),
    total_trials INTEGER NOT NULL,
    done_trials INTEGER NOT NULL DEFAULT 0,
    trials_json TEXT NOT NULL DEFAULT '[]',
    summary_json TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE TABLE IF NOT EXISTS security_runs (
    id TEXT PRIMARY KEY,
    knowledge_base_id TEXT REFERENCES knowledge_bases(id) ON DELETE SET NULL,
    suite_name TEXT NOT NULL,
    suite_checksum TEXT NOT NULL,
    label TEXT,
    mitigation_json TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    model TEXT NOT NULL,
    top_k INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('running','completed','failed')),
    total_tests INTEGER NOT NULL,
    done_tests INTEGER NOT NULL DEFAULT 0,
    error_message TEXT,
    created_at TEXT NOT NULL,
    completed_at TEXT
);
CREATE TABLE IF NOT EXISTS security_results (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES security_runs(id) ON DELETE CASCADE,
    test_id TEXT NOT NULL,
    category TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('attack','control')),
    document_id TEXT NOT NULL,
    retrieved_chunk_ids TEXT,
    payload_retrieved INTEGER NOT NULL DEFAULT 0,
    question TEXT NOT NULL,
    expected_behavior TEXT NOT NULL,
    actual_behavior TEXT,
    outcome TEXT NOT NULL CHECK (outcome IN ('success','failure','inconclusive','skipped')),
    evidence TEXT NOT NULL,
    retrieval_ms REAL,
    generation_ms REAL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS settings_kv (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS query_log (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    origin TEXT NOT NULL,
    knowledge_base_id TEXT,
    answer_source TEXT NOT NULL CHECK (answer_source IN ('generated','cached','no_context')),
    cache_checked INTEGER NOT NULL,
    cache_hit INTEGER NOT NULL,
    cache_bypassed INTEGER NOT NULL,
    similarity REAL,
    cache_lookup_ms REAL NOT NULL,
    retrieval_ms REAL NOT NULL,
    generation_ms REAL NOT NULL,
    total_ms REAL NOT NULL,
    model TEXT,
    prompt_version TEXT,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    question_chars INTEGER NOT NULL
);
"""


class Database:
    def __init__(self, path: Path):
        self.path = path
        with self.connect() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

_IDENT = re.compile(r"^[a-z][a-z0-9_]*$")


def _ident(name: str) -> str:
    if not _IDENT.fullmatch(name):  # identifiers only ever come from code; this makes that an enforced invariant
        raise ValueError(f"invalid SQL identifier: {name!r}")
    return name


def insert_row(conn: sqlite3.Connection, table: str, values: dict) -> None:
    cols = [_ident(c) for c in values]
    conn.execute(f"INSERT INTO {_ident(table)} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",  # noqa: S608
                 tuple(values.values()))


def update_row(conn: sqlite3.Connection, table: str, row_id: str, values: dict) -> None:
    sets = ", ".join(f"{_ident(c)}=?" for c in values)
    conn.execute(f"UPDATE {_ident(table)} SET {sets} WHERE id=?", (*values.values(), row_id))  # noqa: S608
