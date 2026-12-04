"""The LangGraph workflow: a SUPERVISOR delegating to specialist agents (hub-and-spoke, Module 7).

            +--------------------------- supervisor ---------------------------+
            |   (reads the state, decides the next step, delegates, repeats)     |
            v              v                 v               v                  v
         ingest     jd_analyst    screener x N (parallel)   rank     verifier x top-3 (parallel)
                                                                              |
     report <- scheduler (MCP) <- interviewer x approved (parallel) <- human_review (INTERRUPT)

Why a rule-based supervisor instead of an LLM supervisor?
  A hiring pipeline has a known order, and we want every run to be reproducible and auditable.
  An LLM router would cost a call per hop (precious on the free tier) and could skip steps.
  The intelligence lives in the specialists (and the Verifier is a free-roaming tool agent);
  the supervisor's job is coordination: what is still missing, who should do it, in parallel if possible.
  Because it decides from the STATE ("which candidates have no screening yet?"), it is also
  naturally resumable: after a crash it simply delegates whatever is still missing.
"""
from __future__ import annotations

from functools import lru_cache

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, RetryPolicy, Send, interrupt

from .. import db
from ..agents.common import with_retries
from ..agents.interviewer import plan_interview
from ..agents.jd_analyst import analyze_job
from ..agents.scheduler import book_interviews
from ..agents.screener import screen
from ..agents.verifier import verify
from ..models import JobProfile
from ..observability import emit
from ..rag.index import index_resume
from .state import HiringState, WorkerInput

SHORTLIST_SIZE = 3
MIN_SCORE = 45


# --------------------------------------------------------------------------- supervisor
def supervisor(state: HiringState) -> Command:
    run_id = state["run_id"]

    def go(node: str, why: str) -> Command:
        emit(run_id, "supervisor", why, kind="route", data={"to": node})
        return Command(goto=node)

    if not state.get("indexed"):
        return go("ingest", f"New run with {len(state['resumes'])} resumes -> ingestion")
    if not state.get("job"):
        return go("jd_analyst", "Asking the JD Analyst to extract the hiring profile")

    by_id = {r["candidate_id"]: r for r in state["resumes"]}
    done = {s["candidate_id"] for s in state.get("screenings", [])}
    todo = [cid for cid in by_id if cid not in done]
    if todo:
        emit(run_id, "supervisor", f"Delegating {len(todo)} candidates to Screener agents in parallel",
             kind="route", data={"to": "screener", "candidates": todo})
        return Command(goto=[Send("screener", {"run_id": run_id, "candidate": by_id[c], "job": state["job"]})
                             for c in todo])
    if "shortlist" not in state:
        return go("rank", "All candidates screened -> ranking")

    screened = {s["candidate_id"]: s for s in state["screenings"]}
    unverified = [c for c in state["shortlist"] if c not in state.get("verifications", {})]
    if unverified:
        emit(run_id, "supervisor", f"Sending {len(unverified)} shortlisted candidates to the Verifier",
             kind="route", data={"to": "verifier", "candidates": unverified})
        return Command(goto=[Send("verifier", {"run_id": run_id, "candidate": by_id[c], "screening": screened[c]})
                             for c in unverified])
    if "review" not in state:
        return go("human_review", "Shortlist ready -> pausing for recruiter approval")

    approved = state["review"]["approved"]
    unplanned = [c for c in approved if c not in state.get("plans", {})]
    if unplanned:
        emit(run_id, "supervisor", f"Recruiter approved {len(approved)} -> Interview Planner",
             kind="route", data={"to": "interviewer", "candidates": unplanned})
        return Command(goto=[Send("interviewer", {"run_id": run_id, "screening": screened[c],
                                                  "job": state["job"], "note": state["review"].get("note", "")})
                             for c in unplanned])
    if "bookings" not in state:
        return go("scheduler", "Booking interviews through the scheduling MCP server")
    return go("report", "All steps done -> final report")


# --------------------------------------------------------------------------- workers
def ingest(state: HiringState) -> dict:
    """RAG ingestion: store raw resumes in Postgres, chunk + embed into Qdrant. Text is then dropped
    from the graph state so checkpoints stay small (the text lives in Postgres + Qdrant)."""
    run_id, slim = state["run_id"], []
    for r in state["resumes"]:
        if r.get("text"):
            db.save_resume(run_id, r)
            n = index_resume(run_id, r)
            emit(run_id, "ingest", f"Indexed {r['name']}: {n} chunks", data={"candidate_id": r["candidate_id"]})
        slim.append({k: v for k, v in r.items() if k != "text"})
    return {"resumes": slim, "indexed": True}


def jd_analyst(state: HiringState) -> dict:
    run_id = state["run_id"]
    job = with_retries(lambda: analyze_job(state["jd_text"]), what="jd_analyst")
    emit(run_id, "jd_analyst", f"Profile: {job.title} | must-have: {', '.join(s.name for s in job.must_have)}",
         data=job.model_dump())
    return {"job": job.model_dump()}


def screener(inp: WorkerInput) -> dict:
    run_id, cand = inp["run_id"], inp["candidate"]
    emit(run_id, "screener", f"Screening {cand['name']} (retrieving evidence per skill)")
    try:
        res = with_retries(lambda: screen(run_id, cand, JobProfile(**inp["job"])), what=f"screen {cand['name']}")
        emit(run_id, "screener", f"{cand['name']}: score {res['score']}/100 "
                                 f"({sum(s['level'] == 'strong' for s in res['skills'])} strong skills)",
             data={"candidate_id": cand["candidate_id"], "score": res["score"], "flags": res["guardrail_flags"]})
        return {"screenings": [res]}
    except Exception as exc:     # graceful degradation: one bad resume must not sink the whole run
        emit(run_id, "screener", f"{cand['name']}: screening FAILED after retries ({str(exc)[:120]})", kind="error")
        return {"screenings": [{**{k: cand.get(k) for k in ("candidate_id", "name", "email", "github")},
                                "status": "failed", "score": 0, "skills": [], "strengths": [], "gaps": [],
                                "error": str(exc)[:300]}],
                "errors": [f"screener/{cand['candidate_id']}: {str(exc)[:200]}"]}


def rank(state: HiringState) -> dict:
    ok = sorted((s for s in state["screenings"] if s["status"] == "ok"), key=lambda s: -s["score"])
    shortlist = [s["candidate_id"] for s in ok if s["score"] >= MIN_SCORE][:SHORTLIST_SIZE]
    emit(state["run_id"], "ranker", "Ranking: " + ", ".join(f"{s['name']} {s['score']}" for s in ok)
         + f" -> shortlist {len(shortlist)}", data={"shortlist": shortlist})
    return {"shortlist": shortlist}


def verifier(inp: WorkerInput) -> dict:
    run_id, cand = inp["run_id"], inp["candidate"]
    emit(run_id, "verifier", f"Verifying {cand['name']} (GitHub: {cand.get('github') or 'none'})")
    try:
        v = with_retries(lambda: verify(cand, inp["screening"]), what=f"verify {cand['name']}", attempts=2)
        tools = ", ".join(f"{t['tool']}({'ok' if t['ok'] else 'error'})" for t in v["tool_calls"]) or "no tools"
        emit(run_id, "verifier", f"{cand['name']}: {v['status']} [tools: {tools}]", data=v)
    except Exception as exc:
        v = {"candidate_id": cand["candidate_id"], "status": "unverified", "findings": [f"verification failed: {exc}"],
             "sources": [], "tool_calls": []}
        emit(run_id, "verifier", f"{cand['name']}: verification failed, marked unverified", kind="error")
    return {"verifications": {cand["candidate_id"]: v}}


def human_review(state: HiringState) -> dict:
    """HUMAN-IN-THE-LOOP. interrupt() saves a checkpoint and stops the graph. The UI shows the payload;
    when the recruiter decides, the graph is resumed with Command(resume=decision) and interrupt()
    RETURNS that decision right here. Code above interrupt() re-runs on resume, so keep it side-effect free."""
    screened = {s["candidate_id"]: s for s in state["screenings"]}
    decision = interrupt({
        "type": "approve_shortlist",
        "question": "Which candidates should be invited to interview?",
        "shortlist": state["shortlist"],
        "candidates": [{"candidate_id": cid, "name": s["name"], "score": s["score"], "status": s["status"],
                        "verification": state.get("verifications", {}).get(cid, {}).get("status")}
                       for cid, s in screened.items()],
    })
    approved = [c for c in decision.get("approved", []) if c in screened and screened[c]["status"] == "ok"]
    reviewer = decision.get("reviewer") or "recruiter"
    for c in approved:                                # the MCP server checks this table before booking
        db.execute("INSERT INTO approvals (run_id, candidate_id, approved_by, note) VALUES (%s,%s,%s,%s) "
                   "ON CONFLICT DO NOTHING", (state["run_id"], c, reviewer, decision.get("note", "")))
    emit(state["run_id"], "recruiter", f"{reviewer} approved {len(approved)}: {', '.join(approved) or 'nobody'}"
         + (f" | note: {decision['note']}" if decision.get("note") else ""), kind="human")
    return {"review": {"approved": approved, "note": decision.get("note", ""), "reviewer": reviewer}}


def interviewer(inp: WorkerInput) -> dict:
    run_id, s = inp["run_id"], inp["screening"]
    plan = with_retries(lambda: plan_interview(s, inp["job"]["title"], inp.get("note", "")),
                        what=f"plan {s['name']}")
    emit(run_id, "interviewer", f"{s['name']}: {len(plan['questions'])} tailored questions ready", data=plan)
    return {"plans": {s["candidate_id"]: plan}}


def scheduler(state: HiringState) -> dict:
    run_id = state["run_id"]
    screened = {s["candidate_id"]: s for s in state["screenings"]}
    people = [{**screened[c], "invite_message": state["plans"][c]["invite_message"]}
              for c in state["review"]["approved"]]
    bookings = with_retries(lambda: book_interviews(run_id, people), what="scheduler", attempts=2) if people else []
    for b in bookings:
        if b.get("status") in ("booked", "already_booked"):
            emit(run_id, "scheduler", f"{b['name']}: interview {b['slot']} with {b.get('interviewer', '?')}", data=b)
            if b.get("email_status") in ("sent", "already_sent"):
                emit(run_id, "scheduler", f"{b['name']}: invite emailed to {b.get('email_to')}", data=b)
            else:
                emit(run_id, "scheduler", f"{b['name']}: invite email failed: {b.get('email_error')}",
                     kind="error", data=b)
        else:
            emit(run_id, "scheduler", f"{b['name']}: booking refused/failed: {b.get('error')}", kind="error", data=b)
    return {"bookings": bookings}


def report(state: HiringState) -> dict:
    result = {
        "job": state["job"],
        "ranking": [{"candidate_id": s["candidate_id"], "name": s["name"], "score": s["score"], "status": s["status"]}
                    for s in sorted(state["screenings"], key=lambda s: -s["score"])],
        "approved": state["review"]["approved"],
        "bookings": state.get("bookings", []),
        "errors": state.get("errors", []),
    }
    db.set_run_status(state["run_id"], "completed", result)
    emit(state["run_id"], "supervisor", f"Run complete: {len(result['bookings'])} interviews booked", kind="done")
    return {}


# --------------------------------------------------------------------------- graph
def build_graph(checkpointer=None):
    g = StateGraph(HiringState)
    infra_retry = RetryPolicy(max_attempts=3, initial_interval=2.0, backoff_factor=2.0)   # DB / Qdrant / MCP hiccups
    g.add_node("supervisor", supervisor, destinations=("ingest", "jd_analyst", "screener", "rank", "verifier",
                                                       "human_review", "interviewer", "scheduler", "report"))
    g.add_node("ingest", ingest, retry_policy=infra_retry)
    g.add_node("jd_analyst", jd_analyst)
    g.add_node("screener", screener, input_schema=WorkerInput)
    g.add_node("rank", rank)
    g.add_node("verifier", verifier, input_schema=WorkerInput)
    g.add_node("human_review", human_review)
    g.add_node("interviewer", interviewer, input_schema=WorkerInput, retry_policy=infra_retry)
    g.add_node("scheduler", scheduler, retry_policy=infra_retry)
    g.add_node("report", report)

    g.add_edge(START, "supervisor")
    for worker in ("ingest", "jd_analyst", "screener", "rank", "verifier", "human_review", "interviewer", "scheduler"):
        g.add_edge(worker, "supervisor")            # every specialist reports back to the supervisor
    g.add_edge("report", END)
    return g.compile(checkpointer=checkpointer)


@lru_cache
def checkpointer():
    """Postgres checkpointer = durable execution. Same database as the app tables."""
    from langgraph.checkpoint.postgres import PostgresSaver

    saver = PostgresSaver(db.pool())
    saver.setup()                                    # creates checkpoint tables once (idempotent)
    return saver


@lru_cache
def graph():
    return build_graph(checkpointer())
