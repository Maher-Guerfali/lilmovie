"""SQLite persistence — characters, batches, images, LoRAs, jobs.

Thin repository layer over the stdlib ``sqlite3`` module; no ORM needed at
this scale, and the schema doubles as documentation.
"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

_SCHEMA = """
CREATE TABLE IF NOT EXISTS characters (
    id            TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    movie         TEXT DEFAULT '',
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS batches (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    character_id  TEXT NOT NULL REFERENCES characters(id),
    batch_index   INTEGER NOT NULL,
    directory     TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    UNIQUE (character_id, batch_index)
);

CREATE TABLE IF NOT EXISTS images (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id      INTEGER NOT NULL REFERENCES batches(id),
    path          TEXT NOT NULL UNIQUE,
    verdict       TEXT NOT NULL DEFAULT 'pending',
    identity_score REAL,
    prompt        TEXT,
    seed          INTEGER,
    caption       TEXT,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS loras (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    character_id  TEXT NOT NULL REFERENCES characters(id),
    path          TEXT NOT NULL,
    steps         INTEGER,
    dataset_size  INTEGER,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    kind          TEXT NOT NULL,          -- dataset|caption|train|scene|movie
    character_id  TEXT,
    status        TEXT NOT NULL DEFAULT 'queued',  -- queued|running|done|failed
    detail        TEXT DEFAULT '',
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    """Threadsafe-enough SQLite wrapper (one connection, one lock)."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        with self._cursor() as cur:
            cur.executescript(_SCHEMA)

    @contextmanager
    def _cursor(self) -> Iterator[sqlite3.Cursor]:
        with self._lock:
            cur = self._conn.cursor()
            try:
                yield cur
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            finally:
                cur.close()

    # ---------------------------------------------------------- characters

    def upsert_character(self, character_id: str, name: str, movie: str = "") -> None:
        with self._cursor() as cur:
            cur.execute(
                """INSERT INTO characters (id, name, movie, created_at)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET name=excluded.name, movie=excluded.movie""",
                (character_id, name, movie, _now()),
            )

    # ------------------------------------------------------------- batches

    def create_batch(self, character_id: str, batch_index: int, directory: Path) -> int:
        with self._cursor() as cur:
            cur.execute(
                """INSERT INTO batches (character_id, batch_index, directory, created_at)
                   VALUES (?, ?, ?, ?)""",
                (character_id, batch_index, str(directory), _now()),
            )
            return int(cur.lastrowid or 0)

    def next_batch_index(self, character_id: str) -> int:
        with self._cursor() as cur:
            cur.execute(
                "SELECT COALESCE(MAX(batch_index), 0) + 1 FROM batches WHERE character_id = ?",
                (character_id,),
            )
            return int(cur.fetchone()[0])

    # -------------------------------------------------------------- images

    def add_image(
        self,
        batch_id: int,
        path: Path,
        verdict: str,
        identity_score: float | None,
        prompt: str | None,
        seed: int | None,
    ) -> None:
        with self._cursor() as cur:
            cur.execute(
                """INSERT OR REPLACE INTO images
                   (batch_id, path, verdict, identity_score, prompt, seed, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (batch_id, str(path), verdict, identity_score, prompt, seed, _now()),
            )

    def set_verdict(self, path: Path, verdict: str, new_path: Path | None = None) -> None:
        with self._cursor() as cur:
            cur.execute(
                "UPDATE images SET verdict = ?, path = ? WHERE path = ?",
                (verdict, str(new_path or path), str(path)),
            )

    def set_caption(self, path: Path, caption: str) -> None:
        with self._cursor() as cur:
            cur.execute("UPDATE images SET caption = ? WHERE path = ?", (caption, str(path)))

    def count_by_verdict(self, character_id: str, verdict: str) -> int:
        with self._cursor() as cur:
            cur.execute(
                """SELECT COUNT(*) FROM images
                   JOIN batches ON images.batch_id = batches.id
                   WHERE batches.character_id = ? AND images.verdict = ?""",
                (character_id, verdict),
            )
            return int(cur.fetchone()[0])

    def images_for_character(self, character_id: str, verdict: str | None = None) -> list[dict[str, Any]]:
        query = """SELECT images.* FROM images
                   JOIN batches ON images.batch_id = batches.id
                   WHERE batches.character_id = ?"""
        params: list[Any] = [character_id]
        if verdict:
            query += " AND images.verdict = ?"
            params.append(verdict)
        with self._cursor() as cur:
            cur.execute(query + " ORDER BY images.id", params)
            return [dict(row) for row in cur.fetchall()]

    # --------------------------------------------------------------- loras

    def add_lora(self, character_id: str, path: Path, steps: int, dataset_size: int) -> None:
        with self._cursor() as cur:
            cur.execute(
                """INSERT INTO loras (character_id, path, steps, dataset_size, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (character_id, str(path), steps, dataset_size, _now()),
            )

    def loras_for_character(self, character_id: str) -> list[dict[str, Any]]:
        with self._cursor() as cur:
            cur.execute(
                "SELECT * FROM loras WHERE character_id = ? ORDER BY id DESC", (character_id,)
            )
            return [dict(row) for row in cur.fetchall()]

    # ---------------------------------------------------------------- jobs

    def create_job(self, kind: str, character_id: str | None) -> int:
        with self._cursor() as cur:
            cur.execute(
                """INSERT INTO jobs (kind, character_id, status, created_at, updated_at)
                   VALUES (?, ?, 'queued', ?, ?)""",
                (kind, character_id, _now(), _now()),
            )
            return int(cur.lastrowid or 0)

    def update_job(self, job_id: int, status: str, detail: str = "") -> None:
        with self._cursor() as cur:
            cur.execute(
                "UPDATE jobs SET status = ?, detail = ?, updated_at = ? WHERE id = ?",
                (status, detail, _now(), job_id),
            )

    def list_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._cursor() as cur:
            cur.execute("SELECT * FROM jobs ORDER BY id DESC LIMIT ?", (limit,))
            return [dict(row) for row in cur.fetchall()]

    def close(self) -> None:
        self._conn.close()
