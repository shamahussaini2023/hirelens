"""The application service layer: the ONLY place the UI and CLI talk to the workflow.

Keeping this thin layer between the frontend and LangGraph means the Streamlit app, the CLI and the
evals all start/resume runs the same way (same config, same callbacks, same status bookkeeping).
"""
from __future__ import annotations

import threading
import uuid
from pathlib import Path
from typing import Iterator

from langgraph.types import Command

from . import db
from .graph.workflow import graph
from .observability import callbacks, emit, log
from .rag.parsing import parse_resume, read_text


def run_config(run_id: str) -> dict:
    return {
        "configurable": {"thread_id": run_id},      # thread_id = which checkpoint history to use
        "callbacks": callbacks(run_id),             # token tracking + Langfuse
        "metadata": {"run_id": run_id, "langfuse_session_id": run_id},
        "recursion_limit": 60,
    }


def new_run(title: str, jd_text: str, files: list[tuple[str, str]]) -> tuple[str, dict]:
    """files = [(filename, text)]. Returns (run_id, initial graph input)."""
    run_id = uuid.uuid4().hex[:12]
    resumes, seen = [], set()
    for name, text in files:
        r = parse_resume(name, text)
        if r["candidate_id"] in seen:                        # two files with the same name
            r["candidate_id"] += f"-{len(seen)}"
        seen.add(r["candidate_id"])
        resumes.append(r)
    db.create_run(run_id, title, jd_text)
    return run_id, {"run_id": run_id, "title": title, "jd_text": jd_text, "resumes": resumes}


def sample_files() -> tuple[str, list[tuple[str, str]]]:
    root = Path(__file__).resolve().parent.parent / "data" / "sample"
    jd = (root / "job_description.md").read_text(encoding="utf-8")
    return jd, [(p.name, read_text(p)) for p in sorted((root / "resumes").glob("*"))]


def stream(run_id: str, graph_input) -> Iterator[dict]:
    """Run (or continue) the graph and yield live events for the UI.

    graph_input:
      * a dict                 -> start a new run
      * Command(resume=...)    -> answer a human-in-the-loop interrupt
      * None                   -> continue from the last checkpoint (crash recovery)
    """
    db.set_run_status(run_id, "running")
    try:
        for mode, chunk in graph().stream(graph_input, run_config(run_id), stream_mode=["custom", "updates"]):
            if mode == "custom":
                yield chunk
            elif mode == "updates" and "__interrupt__" in chunk:
                yield {"agent": "supervisor", "kind": "interrupt", "message": "Waiting for recruiter approval"}
    except Exception as exc:
        log.exception("run %s failed", run_id)
        db.set_run_status(run_id, "failed")
        emit(run_id, "supervisor", f"Run stopped by an error: {str(exc)[:200]}. You can resume it.", kind="error")
        yield {"agent": "supervisor", "kind": "error", "message": str(exc)[:300]}
        return
    snap = graph().get_state(run_config(run_id))
    if snap.interrupts:
        db.set_run_status(run_id, "awaiting_approval")
    elif not snap.next:
        db.set_run_status(run_id, "completed")


# ---------------------------------------------------------------- background execution
# The UI must never block on a 3-minute run, and a browser refresh must not kill the agents.
# So runs execute in a worker thread; the UI just polls Postgres (events + checkpoint) every 2 s.
_workers: dict[str, threading.Thread] = {}


def start_background(run_id: str, graph_input) -> None:
    if is_active(run_id):
        return
    t = threading.Thread(target=lambda: [None for _ in stream(run_id, graph_input)], daemon=True,
                         name=f"run-{run_id}")
    _workers[run_id] = t
    t.start()


def is_active(run_id: str) -> bool:
    t = _workers.get(run_id)
    return bool(t and t.is_alive())


def state(run_id: str) -> dict:
    """Current values + pending interrupt (if any) for one run."""
    snap = graph().get_state({"configurable": {"thread_id": run_id}})
    return {"values": snap.values or {}, "next": list(snap.next),
            "interrupt": snap.interrupts[0].value if snap.interrupts else None}


def approve(run_id: str, approved: list[str], note: str = "", reviewer: str = "recruiter") -> Iterator[dict]:
    return stream(run_id, Command(resume={"approved": approved, "note": note, "reviewer": reviewer}))


def resume(run_id: str) -> Iterator[dict]:
    """Continue an interrupted/crashed run from its last checkpoint."""
    return stream(run_id, None)
