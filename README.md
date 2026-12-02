# HireLens: an AI hiring team that screens, verifies, asks you, then schedules

> AgentForge 2026 · Theme 1: AI-Powered Talent & Workforce Platforms

## The problem
A recruiter with one opening and 200 resumes spends hours on first-pass screening. Keyword filters
(the usual ATS answer) reward keyword stuffing and miss strong people who describe their work differently.
Then come checking claims, writing interview questions and booking slots, all by hand.

## What HireLens does
You give it a job description and a batch of resumes. A team of specialist agents, coordinated by a
LangGraph supervisor, does the first pass and shows its work:

| Agent | Job | How |
|---|---|---|
| **JD Analyst** | Turns the JD into a structured hiring profile (must-have / nice-to-have skills + synonyms) | Gemini structured output |
| **Screener** ×N (parallel) | Scores each candidate per skill, **citing the exact resume lines** | RAG: hybrid search per skill + guardrails |
| **Ranker** | Ranks and proposes a shortlist | deterministic, weighted scoring |
| **Verifier** ×top-3 (parallel) | Fact-checks claims on GitHub / the web | autonomous ReAct tool-calling agent |
| **You** (human-in-the-loop) | Approve who gets interviewed | LangGraph `interrupt()` |
| **Interview Planner** ×approved | Writes questions aimed at each candidate's gaps + an invite | Gemini structured output |
| **Scheduler** | Books interviews through **our own MCP server** (auth + approval enforced server-side) | MCP client |

Every step is checkpointed in Postgres: close the browser, kill the process, come back tomorrow, and the
run resumes exactly where it stopped.

## Architecture

```mermaid
flowchart LR
    UI["Streamlit UI<br/>live agent timeline · review · costs"] --> SVC["service.py<br/>start / approve / resume"]
    CLI["cli.py"] --> SVC
    SVC --> G

    subgraph G["LangGraph workflow (thread_id = run)"]
        direction TB
        SUP{{"Supervisor<br/>(state-driven router)"}}
        SUP --> ING["Ingest<br/>(RAG indexing)"]
        SUP --> JD["JD Analyst"]
        SUP -- "Send × N" --> SCR["Screener ×N"]
        SUP --> RNK["Ranker"]
        SUP -- "Send × top-3" --> VER["Verifier ×3<br/>(ReAct + tools)"]
        SUP --> HR["Human review<br/>interrupt()"]
        SUP -- "Send × approved" --> INT["Interview Planner"]
        SUP --> SCH["Scheduler<br/>(MCP client)"]
        ING & JD & SCR & RNK & VER & HR & INT & SCH --> SUP
    end

    SCR <--> QD[("Qdrant<br/>resume chunks")]
    ING --> QD
    VER --> GH["GitHub REST API"]
    VER --> TV["Tavily web search"]
    SCH <-- "MCP stdio" --> MCP["hirelens-scheduler<br/>MCP server"]
    MCP --> PG
    G <--> PG[("Postgres<br/>checkpoints · runs · events<br/>token_usage · approvals · interviews")]
    JD & SCR & VER & INT --> LLM["Gemini 3.1 Flash-Lite<br/>(fallback: 3.5 Flash)"]
    G -. callbacks .-> OBS["Token tracker + Langfuse"]
```

**RAG pipeline:** resume (PDF/MD/TXT) → regex contact parsing → **section-aware chunking** (one job or
project per chunk, prefixed with `[Section | Role]` for context) → local **BGE-small embeddings** →
**Qdrant** (payload-filtered by run + candidate) → per skill: **query expansion** (JD Analyst synonyms) →
**hybrid retrieval** (dense + BM25) → **Reciprocal Rank Fusion** → **evidence weighting** (Experience >
Skills list) → numbered evidence E1..En → LLM rating with **citations** → **citation guardrails in code**.

See [docs/BUILD-GUIDE.md](docs/BUILD-GUIDE.md) for the step-by-step explanation of every design decision.

## How the mandatory requirements are met

| Requirement | Where |
|---|---|
| LangGraph core | `hirelens/graph/workflow.py`: StateGraph, `Command` routing, `Send` fan-out, reducers |
| Multi-agent orchestration | Supervisor delegates to 6 specialists; parallel Screeners/Verifiers/Planners |
| Durable workflows + HITL | `PostgresSaver` checkpoints, `interrupt()` for approval, resume after crash (`cli.py resume`) |
| Production RAG | `hirelens/rag/`: ingestion, section-aware chunking, embeddings, hybrid search + RRF, query expansion, source attribution with line numbers |
| External tools / MCP | GitHub API + Tavily (verifier), own FastMCP server with token auth + approval check (scheduler) |
| Production engineering | Postgres storage, 5 layers of retries/fallback, structured logs, per-agent token + latency tracking, Langfuse traces, golden-set evals, unit tests |

## Reliability: what happens when things fail

1. **One HTTP call fails** → Gemini SDK retries (`max_retries=3`), shared **rate limiter** avoids 429s.
2. **The model keeps failing** → `with_fallbacks()` switches to the backup model.
3. **An agent step fails** (bad JSON, flaky tool) → `with_retries()` reruns the step with exponential backoff.
4. **It still fails** → the node records a `failed` result (one bad resume doesn't sink the run) and the UI shows it.
5. **The process dies** → the run resumes from the last Postgres checkpoint; finished candidates aren't redone.
6. **Infra hiccup** (DB/Qdrant/MCP) → LangGraph `RetryPolicy` on those nodes; Qdrant falls back to embedded mode.
7. **Tools** never raise into the LLM: a 404 or rate limit comes back as `{"error": ...}` the agent can reason about.

## Guardrails
* Citations are checked in code: invented evidence IDs are dropped; a rating with no evidence becomes `none`.
* "Strong" needs proof in Experience/Projects: a skill that only appears in a Skills list is capped at `partial`
  (this is what catches keyword-stuffed resumes).
* The Verifier may not treat a web page about a namesake as proof; without a candidate-provided link a
  candidate can never be `verified`.
* The MCP server refuses to book anyone the recruiter did not approve, even if an agent asks it to.

## Evaluation
`evals/run_evals.py` scores each pipeline stage against a human-labelled golden set (`evals/golden.json`):

| Metric | What it checks | Latest |
|---|---|---|
| retrieval_hit_rate | hybrid search returns the chunk holding a known fact | 1.00 |
| jd_concept_recall | JD Analyst captured every must-have concept | 1.00 |
| shortlist_precision / strong_recall | shortlist quality vs labels | 1.00 / 1.00 |
| order_accuracy | strong > maybe > weak in the scores | 1.00 |
| citation_grounding | cited evidence really comes from that candidate's resume | 1.00 |
| stuffer_guard | keyword-stuffed resume gets no "strong" skill | 1.00 |

A full run on 6 resumes uses ~19 LLM calls and ~15k tokens (≈ $0.004 at paid Flash-Lite rates).

## Setup (Windows, PowerShell)

Prerequisites: Python 3.12, [uv](https://docs.astral.sh/uv/), Docker Desktop, a free Gemini API key.

```powershell
cd hirelens
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
copy .env.example .env        # then paste GEMINI_API_KEY (optional: TAVILY_API_KEY, GITHUB_TOKEN, LANGFUSE_*)
docker compose up -d          # Postgres on 5433, Qdrant on 6335
```

## Run

```powershell
.venv\Scripts\streamlit run ui\app.py          # the app: http://localhost:8501
.venv\Scripts\python cli.py run                # terminal version (asks you to approve)
.venv\Scripts\python cli.py list               # past runs
.venv\Scripts\python cli.py resume <run_id>    # continue a crashed/paused run
.venv\Scripts\python evals\run_evals.py        # evaluate the latest sample run
.venv\Scripts\python -m pytest -q              # unit tests (no LLM calls)
```

## Project structure
```
hirelens/
  config.py            settings, LLM factory (rate limit + fallback), local embeddings
  db.py                Postgres pool + app tables
  observability.py     logging, live events, token tracker, Langfuse
  models.py            Pydantic contracts between agents
  service.py           start / stream / approve / resume (used by UI, CLI, evals)
  rag/parsing.py       ingestion + section-aware chunking
  rag/index.py         Qdrant indexing + hybrid retrieval + RRF
  agents/              jd_analyst, screener, verifier (+tools), interviewer, scheduler
  graph/state.py       shared state + reducers
  graph/workflow.py    supervisor, worker nodes, graph, Postgres checkpointer
  mcp_server/scheduling_server.py   our MCP server
ui/app.py              Streamlit frontend
evals/                 golden set + eval runner
tests/                 unit tests
data/sample/           demo JD + 6 synthetic resumes (all people are fictional)
```

## Technology choices (and why)
* **LangGraph** for explicit, checkpointed state machines with fan-out and interrupts.
* **Rule-based supervisor**: the hiring order is known; deterministic routing is cheaper, reproducible and
  resumable. The judgement lives in the specialists, and the Verifier is a free-roaming tool agent.
* **Gemini 3.1 Flash-Lite**: free tier, fast, good structured output; 3.5 Flash as fallback.
* **Local FastEmbed (BGE-small)**: embeddings cost nothing and have no rate limits.
* **Qdrant + BM25**: vectors for meaning, BM25 for exact tech names (`C#`, `pgvector`).
* **Postgres** for both checkpoints and app data: one durable store, easy to back up.
* **MCP** for the calendar so the business rules live in a separate service any agent client can use.
* **Streamlit** to ship a usable UI quickly in Python.

## Limitations and next steps
* Invites are queued in an `interviews` outbox table, not emailed; next: Gmail/Calendar API behind the same MCP server.
* Single-recruiter, no login; next: auth + multi-tenant runs.
* Streamlit runs the graph in-process; for scale, move execution to a worker queue (or LangGraph Platform).
* Bias: the screener only sees skills evidence, but a fairness audit (e.g. name-blind runs) is future work.

## Dependencies & credits
LangGraph, LangChain Core, langchain-google-genai, Qdrant, FastEmbed, rank-bm25, pypdf, MCP Python SDK,
langchain-mcp-adapters, Tavily, Langfuse, psycopg, Streamlit. All sample resumes are fictional; the
`octocat` handle is GitHub's public demo account and is used on purpose to show the red-flag check.
