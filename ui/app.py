"""HireLens frontend (Streamlit). Run:  .venv\\Scripts\\streamlit run ui\\app.py

UX goal from the judging criteria: "does the frontend communicate what the AI is doing?"
So the page always shows (1) where the run is in the pipeline, (2) a live timeline of which agent is
doing what, (3) WHY each score was given, with the resume lines as sources, and (4) what it cost.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from hirelens import db, service
from hirelens.config import env
from hirelens.rag.parsing import read_text

st.set_page_config(page_title="HireLens", page_icon="🔎", layout="wide")

AGENT_ICON = {"supervisor": "🧭", "ingest": "📥", "jd_analyst": "📋", "screener": "🧪", "ranker": "🏁",
              "verifier": "🕵️", "recruiter": "🙋", "interviewer": "🎤", "scheduler": "📅"}
STAGES = [("Ingest", "indexed"), ("JD analysis", "job"), ("Screening", "screenings"), ("Ranking", "shortlist"),
          ("Verification", "verifications"), ("Your review", "review"), ("Interview plans", "plans"),
          ("Scheduling", "bookings")]
LEVEL_BADGE = {"strong": "🟢 strong", "partial": "🟡 partial", "none": "🔴 none"}


def launch(run_id: str, graph_input) -> None:
    """Start/continue the graph in a background worker thread and switch to the run view.
    The agents keep working even if you click around or refresh the page."""
    service.start_background(run_id, graph_input)
    st.session_state["run_id"] = run_id
    st.rerun()


def event_line(e: dict) -> str:
    return f"`{e['ts'].astimezone():%H:%M:%S}` {AGENT_ICON.get(e['agent'], '•')} **{e['agent']}**: {e['message']}"


def render_stages(v: dict, waiting: bool) -> None:
    cols = st.columns(len(STAGES))
    for col, (name, key) in zip(cols, STAGES):
        done = bool(v.get(key)) or (key in v and key in ("bookings", "shortlist"))
        icon = "✅" if done else ("🙋" if name == "Your review" and waiting else "⬜")
        col.markdown(f"{icon}<br><small>{name}</small>", unsafe_allow_html=True)


@st.fragment(run_every=2)
def live_panel(run_id: str) -> None:
    """Re-renders every 2 s while the agents run: pipeline progress + the latest agent events."""
    if not service.is_active(run_id):
        st.rerun()                                   # run paused/finished -> refresh the whole page
    render_stages(service.state(run_id)["values"], waiting=False)
    with st.status("Agents at work... (live, newest first)", expanded=True):
        for e in reversed(db.events(run_id)[-14:]):          # newest first
            (st.error if e["kind"] == "error" else st.markdown)(event_line(e))


# ------------------------------------------------------------------ sidebar
st.sidebar.title("🔎 HireLens")
st.sidebar.caption("Your AI hiring team: screen, verify, approve, schedule.")
if st.sidebar.button("➕ New hiring run", width="stretch"):
    st.session_state.pop("run_id", None)
st.sidebar.subheader("Runs")
STATUS_ICON = {"running": "⏳", "awaiting_approval": "🙋", "completed": "✅", "failed": "⚠️"}
for r in db.list_runs():
    label = f"{STATUS_ICON.get(r['status'], '•')} {r['title'][:28]} · {r['created_at'].astimezone():%d %b %H:%M}"
    if st.sidebar.button(label, key=r["id"], width="stretch"):
        st.session_state["run_id"] = r["id"]

run_id = st.session_state.get("run_id")

# ------------------------------------------------------------------ new run
if not run_id:
    st.header("Start a hiring run")
    sample_jd, sample_files = service.sample_files()
    title = st.text_input("Role", "Senior AI Engineer - Agentic Systems")
    jd = st.text_area("Job description", sample_jd, height=260)
    uploads = st.file_uploader("Resumes (PDF, Markdown or text)", type=["pdf", "md", "txt"], accept_multiple_files=True)
    use_sample = st.checkbox(f"Use the {len(sample_files)} sample resumes", value=not uploads)
    if st.button("🚀 Start the agents", type="primary"):
        files = list(sample_files) if use_sample else []
        tmp = Path("data/runtime/uploads")
        tmp.mkdir(parents=True, exist_ok=True)
        for f in uploads or []:
            path = tmp / f.name
            path.write_bytes(f.getvalue())
            files.append((f.name, read_text(path)))
        if not files:
            st.error("Add at least one resume.")
            st.stop()
        run_id, inp = service.new_run(title, jd, files)
        launch(run_id, inp)
    st.stop()

# ------------------------------------------------------------------ run view
run = db.query("SELECT * FROM runs WHERE id=%s", (run_id,))[0]
s = service.state(run_id)
v = s["values"]
st.header(run["title"])
st.caption(f"Run `{run_id}` · status **{run['status']}** · LangGraph thread checkpointed in Postgres")

if service.is_active(run_id):
    live_panel(run_id)
else:
    render_stages(v, waiting=bool(s["interrupt"]))
    if run["status"] in ("failed", "running") and not s["interrupt"] and s["next"]:
        st.warning("This run stopped before finishing (an error, or the app was restarted). "
                   "Every finished step is saved in Postgres.")
        if st.button("▶️ Resume from last checkpoint", type="primary"):
            launch(run_id, None)

tab_review, tab_cands, tab_timeline, tab_interviews, tab_cost = st.tabs(
    ["🙋 Review", "🧪 Candidates", "🧭 Agent timeline", "📅 Interviews", "💰 Tokens & cost"])

screenings = sorted(v.get("screenings", []), key=lambda x: -x["score"])
verifs = v.get("verifications", {})

with tab_review:
    if s["interrupt"] and not service.is_active(run_id):
        p = s["interrupt"]
        st.subheader(p["question"])
        st.write("The agents shortlisted the candidates marked ⭐. You decide who gets an interview; "
                 "nothing is booked until you approve.")
        names = {c["candidate_id"]: f"{'⭐ ' if c['candidate_id'] in p['shortlist'] else ''}{c['name']} "
                                    f"({c['score']}/100, {c['verification'] or 'not verified'})"
                 for c in p["candidates"] if c["status"] == "ok"}
        chosen = st.multiselect("Invite to interview", list(names), default=p["shortlist"], format_func=names.get)
        note = st.text_input("Note for the Interview Planner (optional)", placeholder="e.g. focus on system design")
        if st.button("✅ Approve and continue", type="primary"):
            from langgraph.types import Command
            launch(run_id, Command(resume={"approved": chosen, "note": note, "reviewer": "recruiter"}))
    elif v.get("review"):
        st.success(f"Approved by {v['review']['reviewer']}: {', '.join(v['review']['approved']) or 'nobody'}")
    else:
        st.info("The review step appears here once screening and verification finish.")

with tab_cands:
    if v.get("job"):
        job = v["job"]
        st.markdown(f"**JD Analyst profile:** {job['title']} ({job['seniority']}, {job['min_years']}+ yrs) · "
                    f"must-have: {', '.join(x['name'] for x in job['must_have'])} · "
                    f"nice: {', '.join(x['name'] for x in job['nice_to_have']) or '-'}")
    if screenings:
        st.dataframe(pd.DataFrame([{
            "Candidate": x["name"], "Score": x["score"], "Shortlisted": x["candidate_id"] in v.get("shortlist", []),
            "Verification": verifs.get(x["candidate_id"], {}).get("status", "-"), "Status": x["status"]}
            for x in screenings]), hide_index=True, width="stretch")
    for x in screenings:
        with st.expander(f"{x['name']} · {x['score']}/100"):
            if x["status"] != "ok":
                st.error(x.get("error"))
                continue
            c1, c2 = st.columns(2)
            c1.markdown("**Strengths**\n" + "\n".join(f"- {t}" for t in x["strengths"]))
            c2.markdown("**Gaps**\n" + "\n".join(f"- {t}" for t in x["gaps"] or ["none noted"]))
            for sk in x["skills"]:
                st.markdown(f"**{sk['skill']}** · {LEVEL_BADGE[sk['level']]} · {sk['reason']}")
                for e in sk["evidence"]:
                    st.caption(f"📄 {e['id']} · {e['section']} · lines {e['lines']}")
                    st.code(e["text"], language=None, wrap_lines=True)
            if x.get("guardrail_flags"):
                st.warning("Guardrails adjusted the LLM's ratings:\n" + "\n".join(f"- {f}" for f in x["guardrail_flags"]))
            vv = verifs.get(x["candidate_id"])
            if vv:
                st.markdown(f"**Verifier: {vv['status']}**")
                st.markdown("\n".join(f"- {f}" for f in vv["findings"]))
                if vv.get("tool_calls"):
                    st.caption("Tools called: " + ", ".join(f"{t['tool']}({'ok' if t['ok'] else 'error'})"
                                                            for t in vv["tool_calls"]))

with tab_timeline:
    evs = db.events(run_id)
    for e in evs:
        (st.error if e["kind"] == "error" else st.markdown)(event_line(e))

with tab_interviews:
    plans = v.get("plans", {})
    rows = db.query("SELECT * FROM interviews WHERE run_id=%s ORDER BY slot", (run_id,))
    if not rows and not plans:
        st.info("Interviews appear here after you approve candidates.")
    if rows:
        sent = sum(b["status"] == "invite_sent" for b in rows)
        c1, c2 = st.columns([3, 1])
        c1.markdown(f"**{sent} of {len(rows)}** invite emails sent (to the Mailpit test inbox, no real mail leaves your PC)")
        c2.link_button("📬 Open inbox", env("MAILPIT_URL", "http://localhost:8025"), width="stretch")
    for b in rows:
        st.markdown(f"### {b['candidate_name']} · {b['slot']}")
        if b["status"] == "invite_sent":
            st.success(f"✉️ Invite emailed to {b['email']}")
        elif b["status"] == "cancelled":
            st.warning("Interview cancelled")
        else:                                   # booked, but the email failed or hasn't gone yet
            st.error(f"Booked, but the invite email was not sent to {b['email'] or '(no email on resume)'}. "
                     "Check that Mailpit is running (docker compose up -d), see the Agent timeline for the error.")
        st.caption(f"Interviewer: {b['interviewer']} · status: {b['status']} · booked via the MCP scheduling server")
        st.text_area("Invite text", b["invite_text"], key=f"inv{b['id']}", height=110)
        plan = plans.get(b["candidate_id"])
        if plan:
            st.markdown("**Tailored questions**\n" + "\n".join(f"{i+1}. {q['question']}  \n   _probes: {q['targets']}_"
                                                             for i, q in enumerate(plan["questions"])))
    for b in v.get("bookings", []):
        if b.get("status") not in ("booked", "already_booked"):
            st.error(f"{b['name']}: {b.get('error')}")

with tab_cost:
    rows = db.token_summary(run_id)
    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df, hide_index=True, width="stretch")
        tin, tout = int(df["input_tokens"].sum()), int(df["output_tokens"].sum())
        c1, c2, c3 = st.columns(3)
        c1.metric("LLM calls", int(df["calls"].sum()))
        c2.metric("Tokens in / out", f"{tin:,} / {tout:,}")
        # flash-lite list price (USD per 1M tokens) used as a reference; free tier costs $0
        c3.metric("Est. cost at paid rates", f"${tin / 1e6 * 0.10 + tout / 1e6 * 0.40:.4f}")
    else:
        st.info("No LLM calls recorded yet.")
