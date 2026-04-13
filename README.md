# RAG + Ollama (FastAPI + React)

Local RAG stack: upload documents, embed with Ollama, store in PostgreSQL, chat with retrieval. The API is **FastAPI** (`backend/`); the UI is **Vite + React** (`frontend/`).

## Prerequisites

- **Python** 3.10+ (3.11 recommended)
- **Node.js** 18+ (for the frontend)
- **PostgreSQL** running locally (or reachable via `DATABASE_URL`)
- **Ollama** installed and running ([https://ollama.com](https://ollama.com))

Pull the models used by default (or change names in `.env`):

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

Ollama should listen on `http://127.0.0.1:11434` unless you override `OLLAMA_HOST`.

## 1. Database

1. Copy `backend/env.example` to `backend/.env` and set `DATABASE_URL` (user, password, host, and database name — e.g. `rag_kb`).
2. From the `backend` folder, create the database if it does not exist:

```powershell
cd backend
python scripts/ensure_database.py
```

If the **pgvector** extension is available in PostgreSQL, the app will use it; otherwise it falls back to `float8[]` plus NumPy for similarity search.

## 2. Backend API

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Ensure `backend/.env` exists (from `env.example`). Then start the server on **port 8080** (matches the Vite proxy default):

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8080 --reload
```

- API base: `http://127.0.0.1:8080`
- OpenAPI docs: `http://127.0.0.1:8080/docs`
- Health: `GET http://127.0.0.1:8080/api/health`

On macOS/Linux, activate the venv with `source .venv/bin/activate` and use the same `uvicorn` command.

## 3. Frontend (dev)

In a **second** terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open the URL Vite prints (default **http://127.0.0.1:5173**). Requests to `/api` are proxied to `http://127.0.0.1:8080` unless you set `VITE_PROXY_TARGET` in `frontend/.env` (see `frontend/env.example`).

### Production build (optional)

```powershell
cd frontend
npm run build
npm run preview
```

For static hosting without the dev proxy, set `VITE_API_BASE` to your API origin (see `frontend/env.example`).

## Quick checklist

| Service    | Typical URL              |
|-----------|---------------------------|
| Ollama    | http://127.0.0.1:11434    |
| PostgreSQL| your `DATABASE_URL`       |
| API       | http://127.0.0.1:8080     |
| UI (dev)  | http://127.0.0.1:5173     |

Start order: PostgreSQL → Ollama → backend (`uvicorn`) → frontend (`npm run dev`).
# My Project
# Local-Ollama
