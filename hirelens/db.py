"""Persistent storage in Postgres (the same database also holds LangGraph's checkpoints).

Two kinds of data live here:
  * LangGraph checkpoints  -> tables created by PostgresSaver.setup(): the workflow's resumable state
  * Our app tables (below) -> things the UI, the MCP server and the evals query directly:
        runs        one row per hiring run (= one LangGraph thread_id)
        resumes     the uploaded resumes (raw text, so we can re-index or show sources)
        events      the agent activity timeline shown in the UI
        token_usage every LLM call: agent, model, input/output tokens
        approvals   which candidates the recruiter approved (the MCP server checks this!)
        interviews  interviews booked by the scheduler via MCP
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from functools import lru_cache

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from .config import DATABASE_URL

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, title TEXT, status TEXT DEFAULT 'running',
    jd_text TEXT, result JSONB, created_at TIMESTAMPTZ DEFAULT now(), updated_at TIMESTAMPTZ DEFAULT now());
CREATE TABLE IF NOT EXISTS resumes (
    run_id TEXT, candidate_id TEXT, name TEXT, email TEXT, github TEXT, filename TEXT, text TEXT,
    PRIMARY KEY (run_id, candidate_id));
CREATE TABLE IF NOT EXISTS events (
    id BIGSERIAL PRIMARY KEY, run_id TEXT, ts TIMESTAMPTZ DEFAULT now(),
    agent TEXT, kind TEXT, message TEXT, data JSONB);
CREATE TABLE IF NOT EXISTS token_usage (
    id BIGSERIAL PRIMARY KEY, run_id TEXT, ts TIMESTAMPTZ DEFAULT now(),
    agent TEXT, model TEXT, input_tokens INT, output_tokens INT, latency_ms INT);
CREATE TABLE IF NOT EXISTS approvals (
    run_id TEXT, candidate_id TEXT, approved_by TEXT, note TEXT, ts TIMESTAMPTZ DEFAULT now(),
    PRIMARY KEY (run_id, candidate_id));
CREATE TABLE IF NOT EXISTS interviews (
    id BIGSERIAL PRIMARY KEY, run_id TEXT, candidate_id TEXT, candidate_name TEXT, email TEXT,
    slot TEXT, interviewer TEXT, invite_text TEXT, status TEXT DEFAULT 'booked',
    created_at TIMESTAMPTZ DEFAULT now(), UNIQUE (run_id, candidate_id));
"""


@lru_cache
def pool() -> ConnectionPool:
    """A small connection pool: opening a Postgres connection costs ~10-50 ms, reusing one is ~free."""
    p = ConnectionPool(DATABASE_URL, min_size=1, max_size=8, open=True,
                       kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row})
    with p.connection() as c:
        for statement in SCHEMA.split(";"):        # one statement per execute (prepared statements)
            if statement.strip():
                c.execute(statement)
    return p


@contextmanager
def conn():
    with pool().connection() as c:
        yield c


def execute(sql: str, params: tuple | dict = ()) -> None:
    with conn() as c:
        c.execute(sql, params)


def query(sql: str, params: tuple | dict = ()) -> list[dict]:
    with conn() as c:
        return c.execute(sql, params).fetchall()


# ---------- small helpers used across the app ----------
def create_run(run_id: str, title: str, jd_text: str) -> None:
    execute("INSERT INTO runs (id, title, jd_text) VALUES (%s, %s, %s) ON CONFLICT (id) DO NOTHING",
            (run_id, title, jd_text))


def set_run_status(run_id: str, status: str, result: dict | None = None) -> None:
    execute("UPDATE runs SET status=%s, result=COALESCE(%s, result), updated_at=now() WHERE id=%s",
            (status, json.dumps(result) if result is not None else None, run_id))


def save_resume(run_id: str, r: dict) -> None:
    execute("""INSERT INTO resumes (run_id, candidate_id, name, email, github, filename, text)
               VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (run_id, candidate_id) DO NOTHING""",
            (run_id, r["candidate_id"], r["name"], r.get("email"), r.get("github"), r["filename"], r["text"]))


def log_event(run_id: str, agent: str, message: str, kind: str = "info", data: dict | None = None) -> None:
    execute("INSERT INTO events (run_id, agent, kind, message, data) VALUES (%s,%s,%s,%s,%s)",
            (run_id, agent, kind, message, json.dumps(data, default=str) if data else None))


def events(run_id: str) -> list[dict]:
    return query("SELECT ts, agent, kind, message, data FROM events WHERE run_id=%s ORDER BY id", (run_id,))


def token_summary(run_id: str) -> list[dict]:
    return query("""SELECT agent, model, count(*) AS calls, sum(input_tokens) AS input_tokens,
                           sum(output_tokens) AS output_tokens, round(avg(latency_ms)) AS avg_latency_ms
                    FROM token_usage WHERE run_id=%s GROUP BY agent, model ORDER BY agent""", (run_id,))


def list_runs(limit: int = 30) -> list[dict]:
    return query("SELECT id, title, status, created_at, updated_at FROM runs ORDER BY created_at DESC LIMIT %s",
                 (limit,))
