"""Namespace-isolated custom knowledge store for Polya AI Screenwriter.

Custom text chunks live in a dedicated table of the Screenwriter KB and are only
retrievable under the exact namespace they were ingested with.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from polia_screenwriter.config import settings
from polia_screenwriter.vector_store import compute_local_embedding


class ScreenwriterKnowledgeStore:
    def __init__(self, db_path: Path | None = None):
        self.db_path = Path(db_path or settings.DB_PATH)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS style_knowledge (
                    chunk_id TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL,
                    track TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    priority INTEGER NOT NULL DEFAULT 0,
                    embedding BLOB NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_style_knowledge_namespace "
                "ON style_knowledge(namespace, track)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_style_knowledge_source "
                "ON style_knowledge(namespace, source_type, source_id)"
            )
            conn.commit()

    @staticmethod
    def _validate_namespace(namespace: str) -> str:
        cleaned = str(namespace or "").strip()
        if not cleaned:
            raise ValueError("namespace wajib diisi untuk isolasi style.")
        return cleaned

    def ingest(self, namespace: str, chunks: Iterable[dict[str, Any]]) -> int:
        namespace = self._validate_namespace(namespace)
        written = 0
        with self._connect() as conn:
            for chunk in chunks:
                chunk_id = str(chunk.get("chunk_id") or "").strip()
                content = str(chunk.get("content") or "").strip()
                if not chunk_id or not content:
                    continue
                vector = compute_local_embedding(content)
                conn.execute(
                    """
                    INSERT OR REPLACE INTO style_knowledge (
                        chunk_id, namespace, track, source_type, source_id,
                        title, content, priority, embedding
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk_id,
                        namespace,
                        str(chunk.get("track") or "screenwriter"),
                        str(chunk.get("source_type") or "note"),
                        str(chunk.get("source_id") or ""),
                        str(chunk.get("title") or "")[:300],
                        content,
                        max(0, min(int(chunk.get("priority") or 0), 100)),
                        vector.astype(np.float32).tobytes(),
                    ),
                )
                written += 1
            conn.commit()
        return written

    def retrieve(
        self,
        namespace: str,
        query: str,
        top_k: int = 5,
        track: str | None = None,
    ) -> list[dict[str, Any]]:
        namespace = self._validate_namespace(namespace)
        query_vector = compute_local_embedding(query)
        sql = (
            "SELECT chunk_id, track, source_type, source_id, title, content, "
            "priority, embedding FROM style_knowledge WHERE namespace = ?"
        )
        params: list[Any] = [namespace]
        if track:
            sql += " AND track = ?"
            params.append(track)
        with self._connect() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        scored: list[tuple[float, sqlite3.Row]] = []
        for row in rows:
            vector = np.frombuffer(row["embedding"], dtype=np.float32)
            similarity = float(np.dot(vector, query_vector)) if vector.shape == query_vector.shape else 0.0
            score = similarity + min(int(row["priority"] or 0), 100) * 0.004
            scored.append((score, row))
        scored.sort(key=lambda entry: (-entry[0], entry[1]["chunk_id"]))
        return [
            {
                "chunk_id": row["chunk_id"],
                "track": row["track"],
                "source_type": row["source_type"],
                "source_id": row["source_id"],
                "title": row["title"],
                "content": row["content"][:1600],
                "priority": int(row["priority"] or 0),
                "score": round(score, 4),
            }
            for score, row in scored[: max(1, min(int(top_k), 20))]
        ]

    def delete(
        self,
        namespace: str,
        *,
        source_type: str | None = None,
        source_id: str | None = None,
    ) -> int:
        namespace = self._validate_namespace(namespace)
        sql = "DELETE FROM style_knowledge WHERE namespace = ?"
        params: list[Any] = [namespace]
        if source_type:
            sql += " AND source_type = ?"
            params.append(source_type)
        if source_id:
            sql += " AND source_id = ?"
            params.append(source_id)
        with self._connect() as conn:
            cursor = conn.execute(sql, tuple(params))
            conn.commit()
            return int(cursor.rowcount)

    def count(self, namespace: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM style_knowledge WHERE namespace = ?",
                (self._validate_namespace(namespace),),
            ).fetchone()
            return int(row[0]) if row else 0
