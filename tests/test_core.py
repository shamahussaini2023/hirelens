"""Fast tests for the deterministic parts (no LLM calls). Run:  .venv\\Scripts\\python -m pytest -q

The LLM parts are covered by evals/run_evals.py; these tests pin down the code that must never
regress: chunking, scoring, citation guardrails, MCP authorization and supervisor routing.
"""
from __future__ import annotations

import uuid

import pytest
from langgraph.types import Command, Send

from hirelens.agents import screener as scr
from hirelens.graph.workflow import supervisor
from hirelens.models import JobProfile, ScreenResult, Skill, SkillMatch
from hirelens.rag.parsing import chunk_resume, parse_resume

RESUME = """# Test Person
test@example.com | github.com/test-user

## Experience
**Engineer, Acme** (2020 - present)
- Built LangGraph agents with Qdrant retrieval.

## Skills
Python, Docker
"""

JOB = JobProfile(title="AI Engineer", must_have=[Skill(name="LangGraph"), Skill(name="Docker")],
                 nice_to_have=[Skill(name="MCP")], min_years=2, summary="x")


def test_parse_and_chunk_keep_sections_and_lines():
    r = parse_resume("test-person.md", RESUME)
    assert (r["candidate_id"], r["email"], r["github"]) == ("test-person", "test@example.com", "test-user")
    chunks = chunk_resume(r)
    sections = [c["section"] for c in chunks]
    assert "Experience" in sections and "Skills" in sections
    exp = next(c for c in chunks if c["section"] == "Experience")
    assert "LangGraph" in exp["text"] and exp["line_start"] == 5


def test_score_is_deterministic_and_weighted():
    skills = [{"skill": "LangGraph", "level": "strong"}, {"skill": "Docker", "level": "partial"},
              {"skill": "MCP", "level": "none"}]
    # must = (1 + 0.4)/2 = 0.7 -> 49 ; nice = 0 ; years 1.0 -> 10  => 59
    assert scr.score(skills, JOB, years=3) == 59
    assert scr.score(skills, JOB, years=3) == scr.score(skills, JOB, years=3)


def test_guardrails_drop_fake_citations_and_downgrade_skill_lists(monkeypatch):
    evidence = {
        "E1": {"chunk_id": "c:1", "section": "Experience", "line_start": 5, "line_end": 6, "text": "[Experience] built"},
        "E2": {"chunk_id": "c:2", "section": "Skills", "line_start": 9, "line_end": 9, "text": "[Skills] Docker"},
    }
    monkeypatch.setattr(scr, "_collect_evidence", lambda *a: evidence)

    class FakeLLM:
        def invoke(self, *a, **k):
            return ScreenResult(skills=[
                SkillMatch(skill="LangGraph", level="strong", evidence_ids=["E1", "E9"], reason="x"),  # E9 invented
                SkillMatch(skill="Docker", level="strong", evidence_ids=["E2"], reason="x"),           # only Skills list
                SkillMatch(skill="MCP", level="partial", evidence_ids=[], reason="x"),                # no evidence
            ], years_experience=4, strengths=["a"], gaps=[])

    monkeypatch.setattr(scr, "structured_llm", lambda schema: FakeLLM())
    out = scr.screen("run", {"candidate_id": "c", "name": "C"}, JOB)
    levels = {s["skill"]: s["level"] for s in out["skills"]}
    assert levels == {"LangGraph": "strong", "Docker": "partial", "MCP": "none"}
    assert [e["id"] for e in out["skills"][0]["evidence"]] == ["E1"]
    assert len(out["guardrail_flags"]) == 3


def test_supervisor_fans_out_only_unscreened_candidates(monkeypatch):
    monkeypatch.setattr("hirelens.graph.workflow.emit", lambda *a, **k: None)
    state = {"run_id": "r", "indexed": True, "job": JOB.model_dump(),
             "resumes": [{"candidate_id": "a", "name": "A"}, {"candidate_id": "b", "name": "B"}],
             "screenings": [{"candidate_id": "a", "status": "ok", "score": 80}]}
    cmd = supervisor(state)
    assert isinstance(cmd, Command)
    sends = cmd.goto if isinstance(cmd.goto, list) else [cmd.goto]
    assert all(isinstance(s, Send) and s.node == "screener" for s in sends)
    assert [s.arg["candidate"]["candidate_id"] for s in sends] == ["b"]   # resume skips finished work


def test_mcp_server_refuses_unapproved_and_bad_token():
    pytest.importorskip("psycopg")
    from hirelens import db
    from hirelens.config import env
    from hirelens.mcp_server import scheduling_server as srv

    try:
        db.query("SELECT 1")
    except Exception:
        pytest.skip("Postgres not running")
    run_id = "test-" + uuid.uuid4().hex[:8]
    slot = srv.list_open_slots(1)["slots"][0]
    with pytest.raises(PermissionError):
        srv.book_interview("wrong-token", run_id, "x", "X", "x@e.com", slot, "hi")
    with pytest.raises(PermissionError):                 # right token, but recruiter never approved "x"
        srv.book_interview(env("HIRELENS_MCP_TOKEN"), run_id, "x", "X", "x@e.com", slot, "hi")
