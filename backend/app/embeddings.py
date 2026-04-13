"""Batched Ollama embeddings with explicit errors (no silent 500s)."""

from __future__ import annotations

import logging

import httpx
import ollama
from fastapi import HTTPException

from app.config import settings

logger = logging.getLogger(__name__)


def _ollama() -> ollama.Client:
    return ollama.Client(host=settings.ollama_host, timeout=settings.ollama_timeout)


def _ollama_http_detail(exc: BaseException) -> str:
    if isinstance(exc, ollama.ResponseError):
        return f"{exc.error} (HTTP {exc.status_code})"
    if isinstance(exc, ollama.RequestError):
        return exc.error
    if isinstance(exc, httpx.HTTPError):
        return str(exc) or type(exc).__name__
    return str(exc)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Embed many strings via Ollama in small batches (avoids huge payloads / timeouts).
    Raises HTTPException with a clear message on model missing, wrong dim, or network errors.
    """
    if not texts:
        return []
    client = _ollama()
    expected = int(settings.embedding_dimensions)
    batch_size = max(1, int(settings.embed_batch_size))
    out: list[list[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        try:
            resp = client.embed(model=settings.ollama_embed_model, input=batch)
        except ollama.ResponseError as e:
            logger.warning("Ollama embed ResponseError: %s", e)
            raise HTTPException(
                status_code=502,
                detail=(
                    f"Ollama embedding failed for model {settings.ollama_embed_model!r}: "
                    f"{_ollama_http_detail(e)}. Pull the model: ollama pull {settings.ollama_embed_model}"
                ),
            ) from e
        except ollama.RequestError as e:
            logger.warning("Ollama embed RequestError: %s", e)
            raise HTTPException(
                status_code=502,
                detail=(
                    f"Cannot reach Ollama at {settings.ollama_host}: {_ollama_http_detail(e)}. "
                    "Is `ollama serve` running?"
                ),
            ) from e
        except httpx.HTTPError as e:
            logger.warning("Ollama embed HTTPError: %s", e)
            raise HTTPException(
                status_code=502,
                detail=f"HTTP error talking to Ollama: {_ollama_http_detail(e)}",
            ) from e

        embs = getattr(resp, "embeddings", None)
        if not embs:
            raise HTTPException(
                status_code=502,
                detail=f"Ollama returned no embeddings for model {settings.ollama_embed_model!r}.",
            )
        if len(embs) != len(batch):
            raise HTTPException(
                status_code=502,
                detail=(
                    f"Ollama returned {len(embs)} embeddings for {len(batch)} inputs; "
                    "try a smaller EMBED_BATCH_SIZE in .env."
                ),
            )

        for row in embs:
            vec = [float(x) for x in row]
            if len(vec) != expected:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Model {settings.ollama_embed_model!r} produced dimension {len(vec)}, "
                        f"but EMBEDDING_DIMENSIONS={expected} in .env. Set EMBEDDING_DIMENSIONS={len(vec)}, "
                        "run Clear index (and DROP TABLE rag_chunks if needed), then upload again."
                    ),
                )
            out.append(vec)

    return out


def run_chat(messages: list[dict[str, str]]) -> str:
    """Single chat completion; maps Ollama failures to HTTPException (never raw 500)."""
    client = _ollama()
    try:
        resp = client.chat(model=settings.ollama_chat_model, messages=messages)
    except ollama.ResponseError as e:
        logger.warning("Ollama chat ResponseError: %s", e)
        raise HTTPException(
            status_code=502,
            detail=(
                f"Ollama chat failed for model {settings.ollama_chat_model!r}: "
                f"{_ollama_http_detail(e)}. Pull the model: ollama pull {settings.ollama_chat_model}"
            ),
        ) from e
    except ollama.RequestError as e:
        logger.warning("Ollama chat RequestError: %s", e)
        raise HTTPException(
            status_code=502,
            detail=(
                f"Cannot reach Ollama at {settings.ollama_host}: {_ollama_http_detail(e)}. "
                "Is `ollama serve` running?"
            ),
        ) from e
    except httpx.HTTPError as e:
        logger.warning("Ollama chat HTTPError: %s", e)
        raise HTTPException(
            status_code=502,
            detail=f"HTTP error talking to Ollama: {_ollama_http_detail(e)}",
        ) from e

    msg = getattr(resp, "message", None)
    if msg is None:
        raise HTTPException(status_code=502, detail="Ollama returned an empty chat response.")
    content = msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "") or ""
    return content.strip()
