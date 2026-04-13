import { useCallback, useEffect, useState } from "react";
import "./App.css";

/** Empty = same origin (Vite proxy). Set VITE_API_BASE=http://127.0.0.1:8080 to call the API directly. */
const API_BASE = (import.meta.env.VITE_API_BASE || "").replace(/\/$/, "");

function apiUrl(path) {
  const p = path.startsWith("/") ? path : `/${path}`;
  return API_BASE ? `${API_BASE}${p}` : p;
}

function formatErrorDetail(detail) {
  if (detail == null || detail === "") return "";
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((item) => {
        if (item && typeof item === "object") {
          const parts = [item.msg, item.type, item.loc && JSON.stringify(item.loc)].filter(
            Boolean
          );
          return parts.join(" ");
        }
        return String(item);
      })
      .filter(Boolean)
      .join("; ");
  }
  if (typeof detail === "object") {
    try {
      return JSON.stringify(detail);
    } catch {
      return String(detail);
    }
  }
  return String(detail);
}

async function api(path, options = {}) {
  const url = apiUrl(path);
  const isFormData = options.body instanceof FormData;
  const headers = { ...(options.headers || {}) };
  if (!isFormData && options.body != null && !headers["Content-Type"]) {
    headers["Content-Type"] = "application/json";
  }
  let res;
  try {
    res = await fetch(url, { ...options, headers });
  } catch (e) {
    const hint =
      API_BASE === ""
        ? " Start the backend (e.g. uvicorn on port 8080) and use the Vite dev server so /api is proxied. Or set VITE_API_BASE in frontend/.env to your API URL."
        : ` Check VITE_API_BASE (${API_BASE}) and that the backend is running.`;
    if (e instanceof TypeError) {
      throw new Error(`Network error (${e.message}).${hint}`);
    }
    throw e;
  }
  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { detail: text || res.statusText };
  }
  if (!res.ok) {
    const msg = formatErrorDetail(data?.detail) || res.statusText;
    throw new Error(msg || `HTTP ${res.status}`);
  }
  return data;
}

export default function App() {
  const [health, setHealth] = useState(null);
  const [uploadMsg, setUploadMsg] = useState("");
  const [drag, setDrag] = useState(false);
  const [chatInput, setChatInput] = useState("");
  const [messages, setMessages] = useState([]);
  const [loadingChat, setLoadingChat] = useState(false);

  const refreshHealth = useCallback(() => {
    api("/api/health")
      .then(setHealth)
      .catch((e) => setHealth({ ok: false, ollama: e.message, postgres: e.message }));
  }, []);

  useEffect(() => {
    refreshHealth();
  }, [refreshHealth]);

  const onFile = async (file) => {
    if (!file) return;
    setUploadMsg("Uploading…");
    const fd = new FormData();
    fd.append("file", file);
    try {
      const r = await api("/api/upload", { method: "POST", body: fd });
      setUploadMsg(`Indexed ${r.chunks_stored} chunks from ${r.filename}`);
    } catch (e) {
      setUploadMsg(`Error: ${e.message}`);
    }
  };

  const onDrop = (e) => {
    e.preventDefault();
    setDrag(false);
    const f = e.dataTransfer.files?.[0];
    if (f) onFile(f);
  };

  const sendChat = async (e) => {
    e.preventDefault();
    const q = chatInput.trim();
    if (!q || loadingChat) return;
    setMessages((m) => [...m, { role: "user", text: q }]);
    setChatInput("");
    setLoadingChat(true);
    try {
      const r = await api("/api/chat", {
        method: "POST",
        body: JSON.stringify({ message: q }),
      });
      setMessages((m) => [
        ...m,
        { role: "assistant", text: r.answer, sources: r.sources || [] },
      ]);
    } catch (err) {
      setMessages((m) => [
        ...m,
        { role: "assistant", text: `Error: ${err.message}`, sources: [] },
      ]);
    } finally {
      setLoadingChat(false);
    }
  };

  const clearChat = () => {
    if (messages.length === 0) return;
    if (!confirm("Clear all messages in this chat?")) return;
    setMessages([]);
  };

  const clearDocs = async () => {
    if (!confirm("Remove all indexed chunks from the vector store?")) return;
    try {
      await api("/api/documents", { method: "DELETE" });
      setUploadMsg("Vector store cleared.");
    } catch (e) {
      setUploadMsg(`Error: ${e.message}`);
    }
  };

  return (
    <div className="app">
      <header>
        <h1>Local RAG</h1>
        <p>
          Upload PDFs or text files, search with embeddings, answer with Ollama
          on your machine.
        </p>
      </header>

      <div className="panels">
        <section className="card">
          <h2>Documents</h2>
          <div
            className={`dropzone ${drag ? "drag" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDrag(true);
            }}
            onDragLeave={() => setDrag(false)}
            onDrop={onDrop}
          >
            Drop a .pdf, .txt, or .md file here
          </div>
          <div className="file-row">
            <label className="btn btn-primary">
              Choose file
              <input
                type="file"
                accept=".pdf,.txt,.md,text/plain,.csv,.log,.json"
                hidden
                onChange={async (e) => {
                  const input = e.target;
                  const f = input.files?.[0];
                  if (f) await onFile(f);
                  input.value = "";
                }}
              />
            </label>
            <button type="button" className="btn btn-ghost" onClick={clearDocs}>
              Clear index
            </button>
          </div>
          {uploadMsg && <div className="status">{uploadMsg}</div>}
          <div
            className={`status ${health?.ok ? "ok" : health ? "err" : ""}`}
          >
            API:{" "}
            {health == null
              ? "checking…"
              : health.postgres != null
                ? `postgres ${health.postgres === "reachable" ? "ok" : health.postgres}`
                : "—"}{" "}
            · Ollama:{" "}
            {health == null
              ? "…"
              : health.ok && health.ollama === "reachable"
                ? "ok"
                : String(health?.ollama ?? "—")}
            {health?.embed_model != null && health?.chat_model != null && (
              <>
                <br />
                <span className="status" style={{ marginTop: "0.35rem" }}>
                  Models: embed={health.embed_model} · chat={health.chat_model}
                </span>
              </>
            )}
          </div>
        </section>

        <section className="card">
          <h2>Ask</h2>
          <div className="chat-log">
            {messages.length === 0 && (
              <div className="bubble">
                <div className="body" style={{ color: "var(--muted)" }}>
                  After you upload documents, ask questions about their content.
                </div>
              </div>
            )}
            {messages.map((msg, i) => (
              <div key={i} className={`bubble ${msg.role}`}>
                <div className="label">{msg.role}</div>
                <div className="body">{msg.text}</div>
                {msg.sources?.length > 0 && (
                  <div className="sources">
                    <strong>Sources:</strong> {msg.sources.join(", ")}
                  </div>
                )}
              </div>
            ))}
            {loadingChat && (
              <div className="bubble assistant">
                <div className="label">assistant</div>
                <div className="body" style={{ color: "var(--muted)" }}>
                  Thinking…
                </div>
              </div>
            )}
          </div>
          <form className="chat-form" onSubmit={sendChat}>
            <textarea
              value={chatInput}
              onChange={(e) => setChatInput(e.target.value)}
              placeholder="Ask something about your documents…"
              disabled={loadingChat}
            />
            <div className="chat-actions">
              <button
                type="submit"
                className="btn btn-primary"
                disabled={loadingChat || !chatInput.trim()}
              >
                Send
              </button>
              <button
                type="button"
                className="btn btn-ghost"
                onClick={clearChat}
                disabled={loadingChat || messages.length === 0}
              >
                Clear chat
              </button>
            </div>
          </form>
        </section>
      </div>
    </div>
  );
}
