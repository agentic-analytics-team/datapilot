"""Transactional SQLite memory. No serialized Python objects or global run search."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import hmac
import json
from pathlib import Path
import re
import sqlite3

from core.agent5_config import settings
from models.agent5_models import Chunk, FactItem, InputContractError, SecurityError


def validate_identifier(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", value):
        raise InputContractError("Invalid run or conversation identifier.")
    return value


def token_hash(token: str) -> str:
    if not isinstance(token, str) or len(token) < 24:
        raise SecurityError("This conversation does not have access to the selected run.")
    return hashlib.sha256(token.encode()).hexdigest()


class MemoryStore:
    def __init__(self, path: Path | None = None):
        self.path = path or settings.MEMORY_DIR / "memory.sqlite3"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY, owner_hash TEXT NOT NULL,
                    content_hash TEXT NOT NULL, revision INTEGER NOT NULL,
                    indexed_at TEXT NOT NULL, warnings TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS chunks (
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    chunk_id TEXT NOT NULL, payload TEXT NOT NULL,
                    PRIMARY KEY(run_id, chunk_id));
                CREATE TABLE IF NOT EXISTS facts (
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    fact_key TEXT NOT NULL, payload TEXT NOT NULL,
                    PRIMARY KEY(run_id, fact_key));
                CREATE TABLE IF NOT EXISTS turns (
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    session_id TEXT NOT NULL, turn_id INTEGER NOT NULL,
                    question TEXT NOT NULL, response TEXT NOT NULL,
                    PRIMARY KEY(run_id, session_id, turn_id));
            """)

    @contextmanager
    def connection(self):
        conn = sqlite3.connect(self.path, timeout=20)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    @staticmethod
    def authorize(conn, run_id: str, token: str):
        validate_identifier(run_id)
        digest = token_hash(token)
        row = conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None or not hmac.compare_digest(row["owner_hash"], digest):
            raise SecurityError("This conversation does not have access to the selected run.")
        return row

    def replace_run(self, run_id: str, token: str, chunks: list[Chunk], facts: list[FactItem], warnings: list[str]):
        validate_identifier(run_id)
        digest = token_hash(token)
        # Ignore timestamps for stable, idempotent ingestion.
        content = {"chunks": [(c.chunk_id, c.text, c.metadata.source_type, c.metadata.section_path) for c in chunks],
                   "facts": [f.model_dump() for f in facts], "warnings": warnings}
        content_hash = hashlib.sha256(json.dumps(content, sort_keys=True, allow_nan=False).encode()).hexdigest()
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            old = conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
            if old:
                self.authorize(conn, run_id, token)
            revision = old["revision"] if old else 0
            changed = old is None or old["content_hash"] != content_hash
            if changed:
                revision += 1
                conn.execute("""INSERT INTO runs VALUES (?,?,?,?,?,?)
                    ON CONFLICT(run_id) DO UPDATE SET content_hash=excluded.content_hash,
                    revision=excluded.revision,indexed_at=excluded.indexed_at,warnings=excluded.warnings""",
                    (run_id, digest, content_hash, revision, datetime.now(timezone.utc).isoformat(), json.dumps(warnings)))
                # Replacements remove stale facts, chunks AND turns from the old evidence revision.
                conn.execute("DELETE FROM chunks WHERE run_id=?", (run_id,))
                conn.execute("DELETE FROM facts WHERE run_id=?", (run_id,))
                conn.execute("DELETE FROM turns WHERE run_id=?", (run_id,))
                conn.executemany("INSERT INTO chunks VALUES (?,?,?)", [(run_id, c.chunk_id, c.model_dump_json()) for c in chunks])
                conn.executemany("INSERT INTO facts VALUES (?,?,?)", [(run_id, f.key, f.model_dump_json()) for f in facts])
        return revision, changed

    def load_run(self, run_id: str, token: str):
        with self.connection() as conn:
            row = self.authorize(conn, run_id, token)
            chunks = [Chunk.model_validate_json(r[0]) for r in conn.execute(
                "SELECT payload FROM chunks WHERE run_id=? ORDER BY chunk_id", (run_id,))]
            return chunks, json.loads(row["warnings"]), row["revision"]

    def history(self, run_id: str, token: str, session_id: str):
        validate_identifier(session_id)
        with self.connection() as conn:
            self.authorize(conn, run_id, token)
            rows = conn.execute("""SELECT turn_id,question,response FROM turns
                WHERE run_id=? AND session_id=? ORDER BY turn_id DESC LIMIT ?""",
                (run_id, session_id, settings.HISTORY_LIMIT)).fetchall()
            return [{"turn_id": r["turn_id"], "question": r["question"], "response": json.loads(r["response"])} for r in reversed(rows)]

    def append_turn(self, run_id: str, token: str, session_id: str, question: str, response: dict, revision: int,
                    additional_runs=None, additional_revisions=None):
        validate_identifier(session_id)
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = self.authorize(conn, run_id, token)
            if row["revision"] != revision:
                raise InputContractError("The evidence changed. Please ask your question again.")
            for other, credential in (additional_runs or {}).items():
                other_row = self.authorize(conn, other, credential)
                if other_row["revision"] != (additional_revisions or {}).get(other):
                    raise InputContractError("A compared run changed. Please ask your question again.")
            turn = conn.execute("SELECT COALESCE(MAX(turn_id),0)+1 FROM turns WHERE run_id=? AND session_id=?",
                                (run_id, session_id)).fetchone()[0]
            saved = {**response, "turn_id": turn}
            conn.execute("INSERT INTO turns VALUES (?,?,?,?,?)", (run_id, session_id, turn, question, json.dumps(saved, allow_nan=False)))
        return saved
