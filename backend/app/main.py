"""
RAG + Multi-Agent + Voice API
Endpoints:
  GET  /api/health
  POST /api/upload
  POST /api/chat          — text chat via orchestrator
  POST /api/voice         — audio → transcribe → orchestrator
  POST /api/feedback      — store rating + comment
  GET  /api/feedback/stats
  DELETE /api/documents
"""
from __future__ import annotations
import logging
from contextlib import asynccontextmanager
from typing import Annotated

import ollama
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.config import settings
from app.documents import chunk_text, extract_text
from app.embeddings import embed_texts
from app.store import PgVectorStore, create_store
from app.agents import Orchestrator

logger = logging.getLogger(__name__)

_store: PgVectorStore | None = None
_orchestrator: Orchestrator | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _store, _orchestrator
    _store = create_store()
    _orchestrator = Orchestrator(_store)
    try:
        yield
    finally:
        _store.close()


app = FastAPI(title="RAG Multi-Agent API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── health ────────────────────────────────────────────────────────────────────

@app.get("/api/health")
def health():
    result: dict = {"ok": True}
    try:
        ollama.Client(host=settings.ollama_host, timeout=15).list()
        result["ollama"] = "reachable"
    except Exception as e:
        result["ok"] = False
        result["ollama"] = str(e)
    try:
        _store.ping()
        result["postgres"] = "reachable"
    except Exception as e:
        result["ok"] = False
        result["postgres"] = str(e)
    result["embed_model"] = settings.ollama_embed_model
    result["chat_model"] = settings.ollama_chat_model
    return result


# ── upload ────────────────────────────────────────────────────────────────────

@app.post("/api/upload")
async def upload(file: Annotated[UploadFile, File()]):
    if not file.filename:
        raise HTTPException(400, "Missing filename")
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file")

    try:
        raw = extract_text(file.filename, data)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e

    chunks = chunk_text(raw, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        raise HTTPException(400, "No text extracted from file.")

    embeddings = embed_texts(chunks)
    n = _store.add_chunks(chunks, embeddings, file.filename)
    return {"filename": file.filename, "chunks_stored": n}


# ── chat ──────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"


@app.post("/api/chat")
def chat(body: ChatRequest):
    msg = body.message.strip()
    if not msg:
        raise HTTPException(400, "Empty message")
    result = _orchestrator.run(msg, session_id=body.session_id)
    return result


# ── voice ─────────────────────────────────────────────────────────────────────

@app.post("/api/voice")
async def voice(file: Annotated[UploadFile, File()], session_id: str = "default"):
    """Accept audio file, transcribe, then run through orchestrator."""
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty audio")

    from app.voice import transcribe
    mime = file.content_type or "audio/webm"
    text = transcribe(data, mime)
    if not text:
        raise HTTPException(422, "Could not transcribe audio. Speak clearly and try again.")

    result = _orchestrator.run(text, session_id=session_id)
    result["transcript"] = text
    return result


# ── feedback ──────────────────────────────────────────────────────────────────

class FeedbackRequest(BaseModel):
    query: str
    response: str
    rating: int = Field(..., ge=1, le=5)
    comment: str = ""


@app.post("/api/feedback")
def feedback(body: FeedbackRequest):
    _store.save_feedback(body.query, body.response, body.rating, body.comment)
    return {"ok": True}


@app.get("/api/feedback/stats")
def feedback_stats():
    return _store.get_feedback_stats()


# ── documents ─────────────────────────────────────────────────────────────────

@app.delete("/api/documents")
def delete_documents():
    _store.clear_chunks()
    return {"ok": True}
