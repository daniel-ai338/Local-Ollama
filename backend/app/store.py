"""PostgreSQL vector store (pgvector or float8[] fallback)."""
from __future__ import annotations

import psycopg
from psycopg import sql
from psycopg_pool import ConnectionPool

from app.config import settings


def _has_pgvector(conn: psycopg.Connection) -> bool:
    with conn.cursor() as cur:
        cur.execute("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
        return cur.fetchone() is not None


def detect_pgvector() -> bool:
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        if _has_pgvector(conn):
            return True
        with conn.cursor() as cur:
            try:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            except Exception:
                pass
        return _has_pgvector(conn)


class PgVectorStore:
    def __init__(self, pool: ConnectionPool, *, use_pgvector: bool) -> None:
        self._pool = pool
        self._pgv = use_pgvector

    def close(self) -> None:
        self._pool.close()

    def ping(self) -> None:
        with self._pool.connection() as conn:
            conn.execute("SELECT 1")

    def ensure_schema(self) -> None:
        dim = int(settings.embedding_dimensions)
        lists = int(settings.pgvector_ivfflat_lists)
        with self._pool.connection() as conn:
            conn.autocommit = True
            with conn.cursor() as cur:
                if self._pgv:
                    cur.execute(sql.SQL(
                        "CREATE TABLE IF NOT EXISTS rag_chunks ("
                        "id BIGSERIAL PRIMARY KEY, source TEXT NOT NULL, "
                        "content TEXT NOT NULL, embedding vector({}) NOT NULL)"
                    ).format(sql.SQL(str(dim))))
                    cur.execute(sql.SQL(
                        "CREATE INDEX IF NOT EXISTS rag_chunks_emb_idx "
                        "ON rag_chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists={})"
                    ).format(sql.SQL(str(lists))))
                else:
                    cur.execute(sql.SQL(
                        "CREATE TABLE IF NOT EXISTS rag_chunks ("
                        "id BIGSERIAL PRIMARY KEY, source TEXT NOT NULL, "
                        "content TEXT NOT NULL, embedding float8[] NOT NULL, "
                        "CONSTRAINT rag_chunks_dim CHECK (array_length(embedding,1)={}))"
                    ).format(sql.SQL(str(dim))))

                # Memory / feedback tables
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS agent_memory (
                        id BIGSERIAL PRIMARY KEY,
                        session_id TEXT NOT NULL,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        created_at TIMESTAMPTZ DEFAULT NOW()
                    )
                """)
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS feedback (
                        id BIGSERIAL PRIMARY KEY,
                        query TEXT NOT NULL,
                        response TEXT NOT NULL,
                        rating INT CHECK (rating BETWEEN 1 AND 5),
                        comment TEXT,
                        created_at TIMESTAMPTZ DEFAULT NOW()
                    )
                """)

    # ── chunks ──────────────────────────────────────────────────────────────

    def add_chunks(self, chunks: list[str], embeddings: list[list[float]], source: str) -> int:
        if not chunks:
            return 0
        rows = [(source, text, emb) for text, emb in zip(chunks, embeddings)]
        with self._pool.connection() as conn:
            conn.executemany(
                "INSERT INTO rag_chunks (source, content, embedding) VALUES (%s, %s, %s)", rows
            )
            conn.commit()
        return len(chunks)

    def query_similar(self, query_emb: list[float], top_k: int) -> list[tuple[str, str]]:
        if self._pgv:
            with self._pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT source, content FROM rag_chunks ORDER BY embedding <=> %s::vector LIMIT %s",
                        (query_emb, top_k),
                    )
                    return [(r[0], r[1]) for r in cur.fetchall()]

        import numpy as np
        q = np.asarray(query_emb, dtype=np.float64)
        qn = np.linalg.norm(q)
        if qn > 0:
            q /= qn
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT source, content, embedding FROM rag_chunks")
                rows = cur.fetchall()
        scored = []
        for src, body, emb in rows:
            v = np.asarray(emb, dtype=np.float64)
            vn = np.linalg.norm(v)
            sim = float(np.dot(q, v / vn)) if vn > 0 else 0.0
            scored.append((sim, src, body))
        scored.sort(key=lambda t: -t[0])
        return [(s, c) for _, s, c in scored[:top_k]]

    def clear_chunks(self) -> None:
        with self._pool.connection() as conn:
            conn.execute("TRUNCATE rag_chunks RESTART IDENTITY")
            conn.commit()

    # ── memory ───────────────────────────────────────────────────────────────

    def save_memory(self, session_id: str, role: str, content: str) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                "INSERT INTO agent_memory (session_id, role, content) VALUES (%s, %s, %s)",
                (session_id, role, content),
            )
            conn.commit()

    def get_memory(self, session_id: str, limit: int = 20) -> list[dict]:
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT role, content FROM agent_memory WHERE session_id=%s ORDER BY created_at DESC LIMIT %s",
                    (session_id, limit),
                )
                rows = cur.fetchall()
        return [{"role": r[0], "content": r[1]} for r in reversed(rows)]

    # ── feedback ─────────────────────────────────────────────────────────────

    def save_feedback(self, query: str, response: str, rating: int, comment: str = "") -> None:
        with self._pool.connection() as conn:
            conn.execute(
                "INSERT INTO feedback (query, response, rating, comment) VALUES (%s, %s, %s, %s)",
                (query, response, rating, comment or None),
            )
            conn.commit()

    def get_feedback_stats(self) -> dict:
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*), AVG(rating) FROM feedback")
                row = cur.fetchone()
        count, avg = row if row else (0, None)
        return {"total": count, "avg_rating": round(float(avg), 2) if avg else None}


def create_store() -> PgVectorStore:
    use_pgv = detect_pgvector()
    pool = ConnectionPool(
        conninfo=settings.database_url,
        configure=(lambda conn: __import__("pgvector.psycopg", fromlist=["register_vector"]).register_vector(conn)) if use_pgv else None,
        min_size=1, max_size=10, open=True,
        kwargs={"autocommit": False},
    )
    store = PgVectorStore(pool, use_pgvector=use_pgv)
    store.ensure_schema()
    return store
