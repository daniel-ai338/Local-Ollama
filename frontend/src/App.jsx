import { useCallback, useEffect, useRef, useState } from "react";
import "./App.css";

const API_BASE = (import.meta.env.VITE_API_BASE || "").replace(/\/$/, "");
const apiUrl = (path) => API_BASE + (path.startsWith("/") ? path : `/${path}`);

// ── HTTP helper ───────────────────────────────────────────────────────────────

async function api(path, options = {}) {
  const isForm = options.body instanceof FormData;
  const headers = { ...options.headers };
  if (!isForm && options.body != null && !headers["Content-Type"])
    headers["Content-Type"] = "application/json";

  let res;
  try {
    res = await fetch(apiUrl(path), { ...options, headers });
  } catch (e) {
    throw new Error(`Network error: ${e.message}. Is the backend running?`);
  }

  const text = await res.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = { detail: text }; }
  if (!res.ok) throw new Error(data?.detail || `HTTP ${res.status}`);
  return data;
}

// ── Feedback stars ────────────────────────────────────────────────────────────

function StarRating({ onRate }) {
  const [hover, setHover] = useState(0);
  const [rated, setRated] = useState(0);
  const rate = (n) => { setRated(n); onRate(n); };
  return (
    <div className="feedback-row">
      <span style={{ fontSize: 12, color: "var(--muted)" }}>Rate:</span>
      {[1, 2, 3, 4, 5].map((n) => (
        <button key={n} className={`star-btn ${n <= (hover || rated) ? "active" : ""}`}
          onMouseEnter={() => setHover(n)} onMouseLeave={() => setHover(0)}
          onClick={() => rate(n)} title={`${n} star${n > 1 ? "s" : ""}`}>★</button>
      ))}
      {rated > 0 && <span style={{ fontSize: 11, color: "var(--success)" }}>Thanks!</span>}
    </div>
  );
}

// ── Message bubble ────────────────────────────────────────────────────────────

function Message({ msg, onFeedback }) {
  const [showSteps, setShowSteps] = useState(false);
  return (
    <div className={`bubble ${msg.role}`}>
      <div className="label">{msg.role}</div>
      <div className="body">{msg.text}</div>
      {msg.sources?.length > 0 && (
        <div className="sources">Sources: {msg.sources.join(", ")}</div>
      )}
      {msg.plan?.length > 0 && (
        <>
          <button className="steps-toggle" onClick={() => setShowSteps((s) => !s)}>
            {showSteps ? "▲ Hide plan" : "▼ Show plan"}
          </button>
          {showSteps && (
            <ol className="steps-list">
              {msg.plan.map((s, i) => <li key={i}>{s}</li>)}
            </ol>
          )}
        </>
      )}
      {msg.role === "assistant" && onFeedback && (
        <StarRating onRate={(r) => onFeedback(r)} />
      )}
    </div>
  );
}

// ── Voice recorder hook ───────────────────────────────────────────────────────

function useVoiceRecorder({ onResult, continuous }) {
  const [recording, setRecording] = useState(false);
  const [status, setStatus] = useState("Ready");
  const mediaRef = useRef(null);
  const chunksRef = useRef([]);
  const streamRef = useRef(null);
  const continuousRef = useRef(continuous);
  useEffect(() => { continuousRef.current = continuous; }, [continuous]);

  const stop = useCallback(async () => {
    if (!mediaRef.current) return;
    mediaRef.current.stop();
  }, []);

  const start = useCallback(async () => {
    if (recording) { stop(); return; }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;
      const recorder = new MediaRecorder(stream);
      mediaRef.current = recorder;
      chunksRef.current = [];

      recorder.ondataavailable = (e) => { if (e.data.size > 0) chunksRef.current.push(e.data); };
      recorder.onstop = async () => {
        setRecording(false);
        setStatus("Transcribing…");
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(chunksRef.current, { type: "audio/webm" });
        const fd = new FormData();
        fd.append("file", blob, "audio.webm");
        try {
          const r = await api("/api/voice", { method: "POST", body: fd });
          onResult(r);
          setStatus(continuousRef.current ? "Listening…" : "Done");
          if (continuousRef.current) setTimeout(() => start(), 300);
        } catch (e) {
          setStatus(`Error: ${e.message}`);
        }
      };

      recorder.start();
      setRecording(true);
      setStatus(continuous ? "Listening (continuous)… click to stop" : "Recording… click to stop");
    } catch (e) {
      setStatus(`Mic error: ${e.message}`);
    }
  }, [recording, stop, onResult, continuous]);

  return { recording, status, start, stop };
}

// ── Main App ──────────────────────────────────────────────────────────────────

export default function App() {
  const [health, setHealth] = useState(null);
  const [uploadMsg, setUploadMsg] = useState("");
  const [drag, setDrag] = useState(false);
  const [chatInput, setChatInput] = useState("");
  const [messages, setMessages] = useState([]);
  const [loading, setLoading] = useState(false);
  const [continuous, setContinuous] = useState(false);
  const [transcript, setTranscript] = useState("");
  const [sessionId] = useState(() => `s_${Date.now()}`);
  const chatEndRef = useRef(null);

  const refreshHealth = useCallback(() => {
    api("/api/health").then(setHealth).catch((e) =>
      setHealth({ ok: false, ollama: e.message, postgres: e.message })
    );
  }, []);

  useEffect(() => { refreshHealth(); }, [refreshHealth]);
  useEffect(() => { chatEndRef.current?.scrollIntoView({ behavior: "smooth" }); }, [messages]);

  // ── send text ──────────────────────────────────────────────────────────────

  const sendMessage = async (text) => {
    const q = text.trim();
    if (!q || loading) return;
    setMessages((m) => [...m, { role: "user", text: q }]);
    setChatInput("");
    setLoading(true);
    try {
      const r = await api("/api/chat", {
        method: "POST",
        body: JSON.stringify({ message: q, session_id: sessionId }),
      });
      setMessages((m) => [...m, {
        role: "assistant",
        text: r.answer,
        sources: r.sources || [],
        plan: r.plan || [],
        query: q,
        response: r.answer,
      }]);
    } catch (e) {
      setMessages((m) => [...m, { role: "assistant", text: `Error: ${e.message}`, sources: [] }]);
    } finally {
      setLoading(false);
    }
  };

  // ── voice result ───────────────────────────────────────────────────────────

  const onVoiceResult = useCallback((r) => {
    setTranscript(r.transcript || "");
    setMessages((m) => [
      ...m,
      { role: "user", text: `🎤 ${r.transcript}` },
      { role: "assistant", text: r.answer, sources: r.sources || [], plan: r.plan || [], query: r.transcript, response: r.answer },
    ]);
  }, []);

  const { recording, status: voiceStatus, start: startRecording } = useVoiceRecorder({
    onResult: onVoiceResult,
    continuous,
  });

  // ── feedback ───────────────────────────────────────────────────────────────

  const submitFeedback = async (msg, rating) => {
    if (!msg.query) return;
    try {
      await api("/api/feedback", {
        method: "POST",
        body: JSON.stringify({ query: msg.query, response: msg.response, rating }),
      });
    } catch (_) { /* silent */ }
  };

  // ── file upload ────────────────────────────────────────────────────────────

  const uploadFile = async (file) => {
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

  const clearDocs = async () => {
    if (!confirm("Remove all indexed documents?")) return;
    try {
      await api("/api/documents", { method: "DELETE" });
      setUploadMsg("Index cleared.");
    } catch (e) {
      setUploadMsg(`Error: ${e.message}`);
    }
  };

  // ── render ─────────────────────────────────────────────────────────────────

  return (
    <div className="app">
      <header>
        <h1>RAG Multi-Agent</h1>
        <p>Voice or text input · Multi-agent reasoning · Document knowledge base</p>
      </header>

      <div className="panels">
        {/* Left panel: docs + voice */}
        <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          <section className="card">
            <h2>Documents</h2>
            <div
              className={`dropzone ${drag ? "drag" : ""}`}
              onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
              onDragLeave={() => setDrag(false)}
              onDrop={(e) => { e.preventDefault(); setDrag(false); uploadFile(e.dataTransfer.files?.[0]); }}
            >
              Drop PDF / text file here
            </div>
            <div className="file-row">
              <label className="btn btn-primary">
                Choose file
                <input type="file" accept=".pdf,.txt,.md,.csv,.json" hidden
                  onChange={(e) => { uploadFile(e.target.files?.[0]); e.target.value = ""; }} />
              </label>
              <button className="btn btn-ghost" onClick={clearDocs}>Clear index</button>
            </div>
            {uploadMsg && <div className="status">{uploadMsg}</div>}
            <div className={`status ${health?.ok ? "ok" : health ? "err" : ""}`}>
              Postgres: {health == null ? "…" : health.postgres === "reachable" ? "ok" : health.postgres} ·{" "}
              Ollama: {health == null ? "…" : health.ok ? "ok" : String(health.ollama ?? "—")}
              {health?.embed_model && <><br />embed={health.embed_model} · chat={health.chat_model}</>}
            </div>
          </section>

          <section className="card">
            <h2>Voice Input</h2>
            <div className="voice-section">
              <div className="voice-controls">
                <button
                  className={`btn btn-record ${recording ? "recording" : ""}`}
                  onClick={startRecording}
                  title={recording ? "Stop recording" : "Start recording"}
                >
                  {recording ? "⏹" : "🎤"}
                </button>
                <label className="toggle-label">
                  <input type="checkbox" checked={continuous} onChange={(e) => setContinuous(e.target.checked)} />
                  Continuous
                </label>
              </div>
              <div className="voice-status">{voiceStatus}</div>
              {transcript && (
                <div className="voice-transcript">"{transcript}"</div>
              )}
              <div className="status" style={{ fontSize: 11 }}>
                Push-to-talk: click mic once to record, click again to stop.
                Continuous: auto-restarts after each response.
              </div>
            </div>
          </section>
        </div>

        {/* Right panel: chat */}
        <section className="card">
          <h2>Chat</h2>
          <div className="chat-log">
            {messages.length === 0 && (
              <div className="bubble">
                <div className="body" style={{ color: "var(--muted)" }}>
                  Upload documents, then ask questions via text or voice.
                </div>
              </div>
            )}
            {messages.map((msg, i) => (
              <Message key={i} msg={msg}
                onFeedback={msg.role === "assistant" ? (r) => submitFeedback(msg, r) : null} />
            ))}
            {loading && (
              <div className="bubble assistant">
                <div className="label">assistant</div>
                <div className="body" style={{ color: "var(--muted)" }}>Thinking…</div>
              </div>
            )}
            <div ref={chatEndRef} />
          </div>

          <form className="chat-form" onSubmit={(e) => { e.preventDefault(); sendMessage(chatInput); }}>
            <textarea
              value={chatInput}
              onChange={(e) => setChatInput(e.target.value)}
              onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendMessage(chatInput); } }}
              placeholder="Ask something… (Enter to send, Shift+Enter for newline)"
              disabled={loading}
            />
            <div className="chat-actions">
              <button type="submit" className="btn btn-primary" disabled={loading || !chatInput.trim()}>Send</button>
              <button type="button" className="btn btn-ghost"
                onClick={() => { if (messages.length && confirm("Clear chat?")) setMessages([]); }}
                disabled={loading || messages.length === 0}>
                Clear chat
              </button>
            </div>
          </form>
        </section>
      </div>
    </div>
  );
}
