"""Dynamic tool registry — tools agents can call by name."""
from __future__ import annotations
import math
import httpx


# ── individual tool functions ────────────────────────────────────────────────

def calculator(expression: str) -> str:
    """Evaluate a safe math expression."""
    allowed = set("0123456789+-*/(). ")
    if not all(c in allowed for c in expression):
        return "Error: unsafe expression"
    try:
        result = eval(expression, {"__builtins__": {}, "math": math})  # noqa: S307
        return str(result)
    except Exception as e:
        return f"Error: {e}"


def api_caller(url: str, method: str = "GET", payload: dict | None = None) -> str:
    """Call an external HTTP API and return the response text."""
    try:
        resp = httpx.request(method.upper(), url, json=payload, timeout=15)
        return resp.text[:2000]
    except Exception as e:
        return f"Error: {e}"


def file_reader(path: str) -> str:
    """Read a local file and return its content (max 4 KB)."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read(4096)
    except Exception as e:
        return f"Error: {e}"


# ── registry ─────────────────────────────────────────────────────────────────

_REGISTRY: dict[str, tuple[callable, str]] = {
    "calculator": (calculator, "Evaluate a math expression. Args: expression (str)"),
    "api_caller": (api_caller, "Call an HTTP API. Args: url, method='GET', payload=None"),
    "file_reader": (file_reader, "Read a local file. Args: path (str)"),
    # rag_search is injected at runtime (needs store access) — see agents.py
}


def list_tools() -> list[dict]:
    return [{"name": k, "description": v[1]} for k, v in _REGISTRY.items()]


def run_tool(name: str, **kwargs) -> str:
    if name not in _REGISTRY:
        return f"Unknown tool: {name!r}. Available: {list(_REGISTRY)}"
    fn, _ = _REGISTRY[name]
    return fn(**kwargs)


def register_tool(name: str, fn: callable, description: str) -> None:
    _REGISTRY[name] = (fn, description)
