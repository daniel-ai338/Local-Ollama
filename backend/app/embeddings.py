"""Ollama embedding and chat helpers."""
from __future__ import annotations
import logging

import httpx
import ollama
from fastapi import HTTPException

from app.config import settings

logger = logging.getLogger(__name__)


def _client() -> ollama.Client:
    return ollama.Client(host=settings.ollama_host, timeout=settings.ollama_timeout)


def _err(exc: BaseException) -> str:
    if isinstance(exc, ollama.ResponseError):
        return f"{exc.error} (HTTP {exc.status_code})"
    return str(exc)


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    client = _client()
    expected = int(settings.embedding_dimensions)
    out: list[list[float]] = []

    for start in range(0, len(texts), settings.embed_batch_size):
        batch = texts[start: start + settings.embed_batch_size]
        try:
            resp = client.embed(model=settings.ollama_embed_model, input=batch)
        except ollama.ResponseError as e:
            raise HTTPException(502, f"Ollama embed error: {_err(e)}. Run: ollama pull {settings.ollama_embed_model}") from e
        except (ollama.RequestError, httpx.HTTPError) as e:
            raise HTTPException(502, f"Cannot reach Ollama at {settings.ollama_host}: {e}") from e

        embs = getattr(resp, "embeddings", None) or []
        if len(embs) != len(batch):
            raise HTTPException(502, f"Ollama returned {len(embs)} embeddings for {len(batch)} inputs.")

        for row in embs:
            vec = [float(x) for x in row]
            if len(vec) != expected:
                raise HTTPException(400, f"Model dim={len(vec)} but EMBEDDING_DIMENSIONS={expected}. Update .env.")
            out.append(vec)

    return out


def run_chat(messages: list[dict]) -> str:
    try:
        resp = _client().chat(model=settings.ollama_chat_model, messages=messages)
    except ollama.ResponseError as e:
        raise HTTPException(502, f"Ollama chat error: {_err(e)}. Run: ollama pull {settings.ollama_chat_model}") from e
    except (ollama.RequestError, httpx.HTTPError) as e:
        raise HTTPException(502, f"Cannot reach Ollama: {e}") from e

    msg = getattr(resp, "message", None)
    if not msg:
        raise HTTPException(502, "Ollama returned empty response.")
    content = msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")
    return (content or "").strip()
