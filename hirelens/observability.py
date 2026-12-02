"""Observability: structured logs, the live agent timeline, token tracking and (optional) Langfuse.

Three audiences, three channels:
  * the developer  -> Python logging (terminal + data/runtime/hirelens.log)
  * the recruiter  -> `emit()` events: saved in Postgres AND pushed live to the UI stream
  * the engineer doing cost/quality reviews -> token_usage table + Langfuse traces
"""
from __future__ import annotations

import logging
import time
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

from . import db
from .config import RUNTIME, env

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s | %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler(RUNTIME / "hirelens.log", encoding="utf-8")],
)
for noisy in ("httpx", "httpx2", "httpcore", "google_genai", "urllib3", "mcp"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
log = logging.getLogger("hirelens")


def emit(run_id: str, agent: str, message: str, kind: str = "info", data: dict | None = None) -> None:
    """Record one step of agent activity.

    1) Postgres `events`  -> the UI can rebuild the timeline at any time (even after a restart)
    2) LangGraph custom stream -> the UI shows it live while the graph is running
    3) the log file       -> for debugging
    """
    log.info("[%s] %s: %s", run_id[:8], agent, message)
    try:
        db.log_event(run_id, agent, message, kind, data)
    except Exception as exc:                      # observability must never crash the workflow
        log.warning("could not store event: %s", exc)
    try:
        from langgraph.config import get_stream_writer

        get_stream_writer()({"agent": agent, "kind": kind, "message": message})
    except Exception:
        pass                                       # not running inside a graph stream: fine


class TokenTracker(BaseCallbackHandler):
    """LangChain callback: fires around every LLM call, records tokens + latency per agent.

    How it knows the agent: each agent calls the LLM with config={"metadata": {"agent": "..."}}.
    LangChain passes that metadata to on_chat_model_start; we remember it by the call's run_id
    and read the usage numbers when on_llm_end fires for the same run_id.
    """

    def __init__(self, run_id: str):
        self.run_id = run_id
        self._started: dict[UUID, tuple[float, str, str]] = {}

    def on_chat_model_start(self, serialized, messages, *, run_id: UUID, metadata=None, **kw: Any):
        meta = metadata or {}
        model = (serialized or {}).get("kwargs", {}).get("model", "?")
        self._started[run_id] = (time.perf_counter(), meta.get("agent", "unknown"), str(model))

    def on_llm_end(self, response, *, run_id: UUID, **kw: Any):
        started, agent, model = self._started.pop(run_id, (time.perf_counter(), "unknown", "?"))
        usage = {}
        try:
            msg = response.generations[0][0].message
            usage = getattr(msg, "usage_metadata", None) or {}
            model = (msg.response_metadata or {}).get("model_name", model)
        except Exception:
            pass
        try:
            db.execute("""INSERT INTO token_usage (run_id, agent, model, input_tokens, output_tokens, latency_ms)
                          VALUES (%s,%s,%s,%s,%s,%s)""",
                       (self.run_id, agent, model, usage.get("input_tokens", 0), usage.get("output_tokens", 0),
                        int((time.perf_counter() - started) * 1000)))
        except Exception as exc:
            log.warning("token tracking failed: %s", exc)

    def on_llm_error(self, error, *, run_id: UUID, **kw: Any):
        _, agent, model = self._started.pop(run_id, (0, "unknown", "?"))
        log.warning("LLM error in %s (%s): %s", agent, model, str(error)[:200])


_langfuse_handler = None


def langfuse_handler():
    """Langfuse callback if keys are set, else None (the app works the same without it)."""
    global _langfuse_handler
    if _langfuse_handler is None and env("LANGFUSE_PUBLIC_KEY") and env("LANGFUSE_SECRET_KEY"):
        try:
            from langfuse.langchain import CallbackHandler

            _langfuse_handler = CallbackHandler()
            log.info("Langfuse tracing ON")
        except Exception as exc:
            log.warning("Langfuse unavailable: %s", exc)
            _langfuse_handler = False
    return _langfuse_handler or None


def callbacks(run_id: str) -> list:
    cbs: list = [TokenTracker(run_id)]
    lf = langfuse_handler()
    if lf:
        cbs.append(lf)
    return cbs
