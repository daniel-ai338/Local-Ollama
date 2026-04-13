from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Annotated

import ollama
import psycopg
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.config import settings
from app.documents import chunk_text, extract_text_from_bytes
from app.embeddings import embed_texts, run_chat
from app.store import PgVectorStore, create_store

logger = logging.getLogger(__name__)

_store: PgVectorStore | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _store
    store = create_store()
    _store = store
    try:
        yield
    finally:
        store.close()


app = FastAPI(title="RAG + Ollama API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _ollama_health_client() -> ollama.Client:
    return ollama.Client(host=settings.ollama_host, timeout=15.0)


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]


@app.get("/api/health")
def health():
    out: dict = {"ok": True}
    try:
        _ollama_health_client().list()
        out["ollama"] = "reachable"
    except Exception as e:
        out["ok"] = False
        out["ollama"] = str(e)
    try:
        _store.ping()
        out["postgres"] = "reachable"
    except Exception as e:
        out["ok"] = False
        out["postgres"] = str(e)
    out["embed_model"] = settings.ollama_embed_model
    out["chat_model"] = settings.ollama_chat_model
    return out


@app.post("/api/upload")
async def upload(file: Annotated[UploadFile, File()]):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")

    try:
        raw = extract_text_from_bytes(file.filename, data)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    chunks = chunk_text(raw, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        raise HTTPException(
            status_code=400,
            detail="No text chunks produced (file may be empty or whitespace only).",
        )

    try:
        embeddings = embed_texts(chunks)
        n = _store.add_chunks(chunks, embeddings, file.filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except HTTPException:
        raise
    except psycopg.Error as e:
        logger.exception("Postgres error during upload")
        raise HTTPException(
            status_code=500,
            detail=f"Database error while saving chunks: {e}",
        ) from e
    except Exception as e:
        logger.exception("Unexpected upload error")
        raise HTTPException(
            status_code=500,
            detail=f"Upload failed ({type(e).__name__}): {e}",
        ) from e

    return {"filename": file.filename, "chunks_stored": n}


@app.post("/api/chat", response_model=ChatResponse)
def chat(body: ChatRequest):
    msg = body.message.strip()
    if not msg:
        raise HTTPException(status_code=400, detail="Empty message")

    try:
        q_emb = embed_texts([msg])[0]
        hits = _store.query_similar(q_emb, settings.retrieve_top_k)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except HTTPException:
        raise
    except psycopg.Error as e:
        logger.exception("Postgres error during chat retrieval")
        raise HTTPException(
            status_code=500,
            detail=f"Database error during search: {e}",
        ) from e

    if not hits:
        return ChatResponse(
            answer="No documents are indexed yet. Upload a PDF or text file first.",
            sources=[],
        )

    context_blocks = []
    sources: list[str] = []
    for src, doc in hits:
        if src not in sources:
            sources.append(src)
        context_blocks.append(f"[Source: {src}]\n{doc}")
    context = "\n\n---\n\n".join(context_blocks)
    system = (
        "You are a precise assistant. Answer using only the context below. "
        "If the context does not contain enough information, say you do not know. "
        "Cite which source filenames you used when relevant."
    )
    user = f"Context:\n{context}\n\nQuestion:\n{msg}"

    try:
        answer = run_chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Unexpected chat error")
        raise HTTPException(
            status_code=500,
            detail=f"Chat failed ({type(e).__name__}): {e}",
        ) from e

    return ChatResponse(answer=answer, sources=sources)


@app.delete("/api/documents")
def delete_documents():
    try:
        _store.clear()
    except psycopg.Error as e:
        logger.exception("Postgres error clearing documents")
        raise HTTPException(status_code=500, detail=str(e)) from e
    return {"ok": True}
