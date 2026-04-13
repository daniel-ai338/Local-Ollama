"""
Multi-agent orchestration.

Agents: planner, retriever, analyzer, executor, memory
The orchestrator breaks a user query into steps and runs them.
"""
from __future__ import annotations
import json
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from app.embeddings import run_chat
from app.tools import list_tools, run_tool, register_tool

if TYPE_CHECKING:
    from app.store import PgVectorStore

logger = logging.getLogger(__name__)


# ── shared context passed between agents ─────────────────────────────────────

@dataclass
class AgentContext:
    query: str
    session_id: str
    store: "PgVectorStore"
    history: list[dict] = field(default_factory=list)   # prior conversation turns
    retrieved_docs: list[tuple[str, str]] = field(default_factory=list)
    plan: list[str] = field(default_factory=list)
    analysis: str = ""
    final_answer: str = ""
    steps_log: list[dict] = field(default_factory=list)

    def log_step(self, agent: str, output: str) -> None:
        self.steps_log.append({"agent": agent, "output": output})
        logger.debug("[%s] %s", agent, output[:200])


# ── base agent ────────────────────────────────────────────────────────────────

class BaseAgent:
    name: str = "base"

    def _llm(self, system: str, user: str) -> str:
        return run_chat([{"role": "system", "content": system}, {"role": "user", "content": user}])

    def run(self, ctx: AgentContext) -> None:
        raise NotImplementedError


# ── planner ───────────────────────────────────────────────────────────────────

class PlannerAgent(BaseAgent):
    name = "planner"

    def run(self, ctx: AgentContext) -> None:
        system = (
            "You are a planning agent. Break the user's request into 2-5 clear, numbered steps. "
            "Output ONLY a JSON array of step strings, e.g. [\"step1\", \"step2\"]."
        )
        raw = self._llm(system, ctx.query)
        try:
            start, end = raw.index("["), raw.rindex("]") + 1
            ctx.plan = json.loads(raw[start:end])
        except Exception:
            ctx.plan = [ctx.query]  # fallback: single step
        ctx.log_step(self.name, f"Plan: {ctx.plan}")


# ── retriever ─────────────────────────────────────────────────────────────────

class RetrieverAgent(BaseAgent):
    name = "retriever"

    def run(self, ctx: AgentContext) -> None:
        from app.embeddings import embed_texts
        from app.config import settings
        try:
            q_emb = embed_texts([ctx.query])[0]
            ctx.retrieved_docs = ctx.store.query_similar(q_emb, settings.retrieve_top_k)
        except Exception as e:
            ctx.retrieved_docs = []
            logger.warning("Retriever failed: %s", e)
        ctx.log_step(self.name, f"Retrieved {len(ctx.retrieved_docs)} docs")


# ── analyzer ──────────────────────────────────────────────────────────────────

class AnalyzerAgent(BaseAgent):
    name = "analyzer"

    def run(self, ctx: AgentContext) -> None:
        if not ctx.retrieved_docs:
            ctx.analysis = "No documents available for analysis."
            ctx.log_step(self.name, ctx.analysis)
            return

        context_text = "\n\n---\n\n".join(f"[{src}]\n{doc}" for src, doc in ctx.retrieved_docs)
        system = (
            "You are an analysis agent. Given retrieved document context and a user query, "
            "produce a structured analysis: key facts, relevant points, and any gaps."
        )
        user = f"Query: {ctx.query}\n\nContext:\n{context_text}"
        ctx.analysis = self._llm(system, user)
        ctx.log_step(self.name, ctx.analysis[:300])


# ── executor ──────────────────────────────────────────────────────────────────

class ExecutorAgent(BaseAgent):
    name = "executor"

    def run(self, ctx: AgentContext) -> None:
        tools_desc = json.dumps(list_tools(), indent=2)
        system = (
            "You are an executor agent. You can call tools to complete tasks. "
            f"Available tools:\n{tools_desc}\n\n"
            "If a tool is needed, respond with JSON: {\"tool\": \"name\", \"args\": {...}}. "
            "Otherwise respond with the final answer directly."
        )
        user = (
            f"Plan steps: {ctx.plan}\n\n"
            f"Analysis: {ctx.analysis}\n\n"
            f"User query: {ctx.query}"
        )
        raw = self._llm(system, user)

        # Try to detect a tool call
        try:
            start = raw.index("{")
            end = raw.rindex("}") + 1
            call = json.loads(raw[start:end])
            if "tool" in call:
                tool_result = run_tool(call["tool"], **call.get("args", {}))
                ctx.log_step(self.name, f"Tool {call['tool']} → {tool_result[:200]}")
                # Feed result back for final answer
                raw = self._llm(
                    "You are a helpful assistant. Incorporate the tool result into a final answer.",
                    f"Query: {ctx.query}\nTool result: {tool_result}",
                )
        except (ValueError, json.JSONDecodeError):
            pass  # no tool call, raw is the answer

        ctx.final_answer = raw.strip()
        ctx.log_step(self.name, ctx.final_answer[:300])


# ── memory agent ──────────────────────────────────────────────────────────────

class MemoryAgent(BaseAgent):
    name = "memory"

    def load(self, ctx: AgentContext) -> None:
        ctx.history = ctx.store.get_memory(ctx.session_id)
        ctx.log_step(self.name, f"Loaded {len(ctx.history)} memory turns")

    def save(self, ctx: AgentContext) -> None:
        ctx.store.save_memory(ctx.session_id, "user", ctx.query)
        ctx.store.save_memory(ctx.session_id, "assistant", ctx.final_answer)
        ctx.log_step(self.name, "Memory saved")

    def run(self, ctx: AgentContext) -> None:
        self.load(ctx)


# ── orchestrator ──────────────────────────────────────────────────────────────

class Orchestrator:
    """Runs agents in sequence: memory → planner → retriever → analyzer → executor → memory(save)."""

    def __init__(self, store: "PgVectorStore") -> None:
        self._store = store
        self._memory = MemoryAgent()
        self._planner = PlannerAgent()
        self._retriever = RetrieverAgent()
        self._analyzer = AnalyzerAgent()
        self._executor = ExecutorAgent()

        # Register rag_search tool so executor can call it
        def rag_search(query: str) -> str:
            from app.embeddings import embed_texts
            from app.config import settings
            try:
                emb = embed_texts([query])[0]
                hits = store.query_similar(emb, settings.retrieve_top_k)
                return "\n\n".join(f"[{s}] {c}" for s, c in hits) or "No results."
            except Exception as e:
                return f"Error: {e}"

        register_tool("rag_search", rag_search, "Search indexed documents. Args: query (str)")

    def run(self, query: str, session_id: str = "default") -> dict:
        ctx = AgentContext(query=query, session_id=session_id, store=self._store)

        self._memory.load(ctx)
        self._planner.run(ctx)
        self._retriever.run(ctx)
        self._analyzer.run(ctx)
        self._executor.run(ctx)
        self._memory.save(ctx)

        sources = list({src for src, _ in ctx.retrieved_docs})
        return {
            "answer": ctx.final_answer,
            "sources": sources,
            "plan": ctx.plan,
            "analysis": ctx.analysis,
            "steps": ctx.steps_log,
        }
