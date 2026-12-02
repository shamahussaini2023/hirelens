# Demo video script (about 4 minutes)

**Before recording:** `docker compose up -d`, start the UI (`.venv\Scripts\streamlit run ui\app.py`),
and keep one *completed* run and one *stopped* run in the sidebar (`cli.py run`, then press Ctrl+C
during screening).

| Time | Show | Say |
|---|---|---|
| 0:00 | Title slide or README top | "Recruiters spend hours on first-pass screening, and keyword filters are easy to game. HireLens is an AI hiring team that screens with evidence, fact-checks, asks the recruiter, then books interviews." |
| 0:20 | Architecture diagram (README) | "A LangGraph supervisor delegates to six specialists. Screeners and verifiers run in parallel. Everything is checkpointed in Postgres. Scheduling goes through our own MCP server." |
| 0:50 | New run → Start the agents | "Six resumes, one job description." Point at the live timeline: JD analyst, then six screeners in parallel. |
| 1:30 | Candidates tab → expand Priya, then Rahul | "Every rating cites the exact resume lines. Rahul lists every buzzword in his Skills section, but the guardrail caps keyword-only skills at partial, so he scores 35." |
| 2:00 | Verifier results | "The verifier is a tool-calling agent. It checked GitHub and found that Priya's link is GitHub's mascot account, so it raised a red flag. Arjun's account doesn't exist, so he's unverified." |
| 2:20 | Review tab | "The graph is paused by `interrupt()`. Nothing is booked without me. I'll drop Priya until we clear the red flag and add a note." → Approve |
| 2:50 | Interviews tab | "The planner wrote questions aimed at each person's gaps, and the scheduler booked slots through the MCP server. That server refuses anyone I didn't approve." |
| 3:15 | Sidebar → the stopped run → Resume | "This run crashed mid-screening. Resume continues from the last checkpoint, and only the unfinished candidates are re-screened." |
| 3:40 | Tokens & cost tab, then the terminal running `evals\run_evals.py` | "Tokens per agent, about 19 calls and 15k tokens per run. Evals score each stage against a labelled golden set." |
| 4:00 | Close | "LangGraph, RAG with citations, a human in the loop, MCP, and durable, observable runs. Thanks!" |
