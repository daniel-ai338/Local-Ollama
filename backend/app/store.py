from __future__ import annotations

import psycopg
from psycopg import sql
from psycopg_pool import ConnectionPool

from app.config import settings


def _pgvector_enabled(conn: psycopg.Connection) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT 1 FROM pg_extension WHERE extname = %s",
            ("vector",),
        )
        return cur.fetchone() is not None


def _try_enable_pgvector(conn: psycopg.Connection) -> bool:
    with conn.cursor() as cur:
        try:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        except Exception:
            pass
    return _pgvector_enabled(conn)


def detect_pgvector_mode() -> bool:
    """True if database has pgvector; tries CREATE EXTENSION once."""
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        if _pgvector_enabled(conn):
            return True
        return _try_enable_pgvector(conn)


def _configure_pgvector(conn) -> None:
    from pgvector.psycopg import register_vector

    register_vector(conn)


class PgVectorStore:
    """Chunk storage in PostgreSQL: pgvector when available, else float8[] + NumPy search."""

    def __init__(self, pool: ConnectionPool, *, use_pgvector: bool) -> None:
        self._pool = pool
        self._use_pgvector = use_pgvector

    def close(self) -> None:
        self._pool.close()

    def ensure_schema(self) -> None:
        dim = int(settings.embedding_dimensions)
        lists = int(settings.pgvector_ivfflat_lists)
        if not (1 <= dim <= 16000 and 1 <= lists <= 10000):
            raise ValueError("Invalid embedding_dimensions or pgvector_ivfflat_lists")
        with self._pool.connection() as conn:
            conn.autocommit = True
            with conn.cursor() as cur:
                if self._use_pgvector:
                    cur.execute(
                        sql.SQL(
                            "CREATE TABLE IF NOT EXISTS rag_chunks ("
                            "id BIGSERIAL PRIMARY KEY, "
                            "source TEXT NOT NULL, "
                            "content TEXT NOT NULL, "
                            "embedding vector({}) NOT NULL)"
                        ).format(sql.SQL(str(dim)))
                    )
                    cur.execute(
                        sql.SQL(
                            "CREATE INDEX IF NOT EXISTS rag_chunks_embedding_ivfflat "
                            "ON rag_chunks USING ivfflat (embedding vector_cosine_ops) "
                            "WITH (lists = {})"
                        ).format(sql.SQL(str(lists)))
                    )
                else:
                    cur.execute(
                        sql.SQL(
                            "CREATE TABLE IF NOT EXISTS rag_chunks ("
                            "id BIGSERIAL PRIMARY KEY, "
                            "source TEXT NOT NULL, "
                            "content TEXT NOT NULL, "
                            "embedding float8[] NOT NULL, "
                            "CONSTRAINT rag_chunks_embedding_dim "
                            "CHECK (array_length(embedding, 1) = {})"
                            ")"
                        ).format(sql.SQL(str(dim)))
                    )

    def ping(self) -> None:
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")

    def add_chunks(
        self,
        chunks: list[str],
        embeddings: list[list[float]],
        source: str,
    ) -> int:
        if not chunks:
            return 0
        dim = settings.embedding_dimensions
        for emb in embeddings:
            if len(emb) != dim:
                raise ValueError(
                    f"Embedding length {len(emb)} does not match EMBEDDING_DIMENSIONS={dim}"
                )
        rows = [(source, text, emb) for text, emb in zip(chunks, embeddings)]
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO rag_chunks (source, content, embedding) VALUES (%s, %s, %s)",
                    rows,
                )
            conn.commit()
        return len(chunks)

    def query_similar(
        self, query_embedding: list[float], top_k: int
    ) -> list[tuple[str, str]]:
        if len(query_embedding) != settings.embedding_dimensions:
            raise ValueError("Query embedding dimension mismatch")
        if self._use_pgvector:
            with self._pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT source, content FROM rag_chunks "
                        "ORDER BY embedding <=> %s::vector LIMIT %s",
                        (query_embedding, top_k),
                    )
                    return [(str(r[0]), str(r[1])) for r in cur.fetchall()]

        import numpy as np

        q = np.asarray(query_embedding, dtype=np.float64)
        qn = np.linalg.norm(q)
        if qn > 0:
            q = q / qn
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT source, content, embedding FROM rag_chunks")
                rows = cur.fetchall()
        scored: list[tuple[float, str, str]] = []
        for src, body, emb in rows:
            v = np.asarray(emb, dtype=np.float64)
            vn = np.linalg.norm(v)
            sim = float(np.dot(q, v / vn)) if vn > 0 else 0.0
            scored.append((sim, str(src), str(body)))
        scored.sort(key=lambda t: -t[0])
        return [(s, c) for _, s, c in scored[:top_k]]

    def clear(self) -> None:
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("TRUNCATE rag_chunks RESTART IDENTITY")
            conn.commit()


def create_store() -> PgVectorStore:
    use_pg = detect_pgvector_mode()
    pool = ConnectionPool(
        conninfo=settings.database_url,
        configure=_configure_pgvector if use_pg else None,
        min_size=1,
        max_size=10,
        open=True,
        kwargs={"autocommit": False},
    )
    store = PgVectorStore(pool, use_pgvector=use_pg)
    store.ensure_schema()
    return store
