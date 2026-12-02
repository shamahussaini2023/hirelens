# HireLens build guide: every step, how and why

This is the walkthrough to read before the demo. Each step says **what** we built, **how** it works,
**why** we chose it (the trade-off a judge may ask about), which **course module** it comes from, and a
command to **try it**. Read it top to bottom with the code open next to it.

---

## Step 0: The product decision
**What:** a recruiter's AI hiring team (Theme 1). Input: one job description + N resumes. Output: a
ranked, evidence-backed shortlist, fact-checks, the recruiter's approval, tailored interview plans and
booked interviews.

**Why this product:** first-pass screening is slow and keyword filters are easy to game. A useful AI
here must (a) show its evidence, (b) let a human decide, and (c) take real actions afterwards. Those
three map exactly onto the hackathon's must-haves: RAG with sources, HITL, and tools/MCP.

**Why not an LLM that reads all resumes in one prompt?** It can't cite reliably, the cost grows with
every resume, one bad answer ruins the batch, and you can't resume half-way. Splitting the work into
agents with typed contracts fixes all four.

---

## Step 1: Project skeleton and infrastructure
**Files:** `docker-compose.yml`, `.env.example`, `requirements.txt`, `hirelens/config.py`

**How:**
* Docker runs **Postgres** (port 5433) and **Qdrant** (port 6335). Shifted ports avoid clashing with the
  course containers already on 5432/6333.
* `config.py` reads `hirelens\.env`, then falls back to `course-labs\.env`, so your existing Gemini and
  Tavily keys just work and are never copied around.
* `structured_llm(Schema)` = Gemini + Pydantic schema + **automatic fallback model**.
* One **shared rate limiter** (12 requests/min) for all agents.

**Why:**
* Postgres serves both LangGraph checkpoints and app data: one durable store to back up.
* The rate limiter matters because 6 parallel screeners on the free tier would trigger instant 429s.
  Spacing calls out is cheaper than failing and retrying. (Module 7: reliability.)
* Local FastEmbed embeddings (BGE-small, 384-dim) cost $0 and have no rate limit. (Module 2.)

**Try it:** `docker compose up -d` then `docker ps` shows `hirelens-postgres` and `hirelens-qdrant`.

---

## Step 2: RAG over resumes
**Files:** `hirelens/rag/parsing.py`, `hirelens/rag/index.py`

**How (the 5 RAG stages from Module 2):**
1. **Ingest:** read PDF/MD/TXT (`pypdf` for PDFs). Pull name/email/GitHub with **regex**. No LLM is
   needed for that, so it's free and deterministic.
2. **Chunk (section-aware):** split on resume sections (Experience, Projects, Skills...) and start a
   new chunk at every job title (`**Senior ML Engineer, Acme**`). Each chunk gets a context prefix like
   `[Experience | Senior ML Engineer, Medisure]` and keeps its **line numbers**.
3. **Embed + store:** BGE-small vectors go into Qdrant with payload `run_id`, `candidate_id`, `section`,
   lines. Point IDs are `uuid5(run_id/chunk_id)`, so re-indexing after a crash **overwrites instead of
   duplicating** (idempotency).
4. **Retrieve (hybrid):** for each skill, search **only that candidate's chunks** (metadata filter) with
   the skill name and its synonyms (**query expansion**). Dense ranking and **BM25** ranking are fused
   with **Reciprocal Rank Fusion**: `score = Σ 1/(60 + rank)`.
5. **Evidence weighting:** Experience/Projects chunks ×1.3/1.2, Skills list ×0.8. A bullet that says
   what you *built* is stronger proof than a keyword in a list.

**Why each choice (Module 3, production RAG):**
* *Fixed-size chunks* would cut a job in half and mix two jobs. Section-aware chunks are self-contained
  evidence, which also makes the citations readable.
* *Dense only* blurs exact tech names ("pgvector" vs "Postgres"); *BM25 only* misses paraphrases
  ("built agent workflows" for LangGraph). Hybrid gets both.
* *RRF* needs no score normalisation between BM25 (unbounded) and cosine (0-1). That's why it's the
  standard way to fuse.
* *Metadata filter per candidate* means evidence can never leak from someone else's resume. The
  `citation_grounding` eval checks exactly this.

**Try it:** `.venv\Scripts\python evals\run_evals.py` and look at `retrieval_hit_rate`.

---

## Step 3: The specialist agents
**Files:** `hirelens/models.py`, `hirelens/agents/*.py`

Every agent has a **Pydantic contract** (`models.py`). `with_structured_output` makes Gemini return
JSON that Pydantic validates. A malformed answer raises an error, which triggers retry/fallback
instead of passing garbage on.

| Agent | LLM? | Key idea |
|---|---|---|
| JD Analyst | 1 call/run | Runs **once**, so every candidate is judged against the same yardstick. Also produces the synonyms used for query expansion. |
| Screener | 1 call/candidate | Retrieve → numbered evidence `E1..En` → LLM rates each skill and **must cite IDs** → **guardrails in code** → score in code. |
| Verifier | 2-4 calls/candidate | A real **ReAct loop** (Module 4): the LLM chooses tools (`github_profile`, `github_repos`, `web_search`), reads results, repeats, max 3 rounds. |
| Interview Planner | 1 call/approved | Questions target the *partial/none* skills and gaps; uses the recruiter's note. |
| Scheduler | 0 calls | MCP client. The decision was the human's; an LLM here adds cost and risk, no judgement. |

**Why compute the score in Python?** LLM numbers drift (78 vs 81 for the same resume). Weighted
formula: 70% must-have, 20% nice-to-have, 10% years. It is reproducible and explainable, and it's
unit-tested.

**Guardrails (Module 6 critic idea, done in code):**
* Citation IDs that don't exist are **dropped**.
* A rating with no valid evidence becomes **none**.
* "Strong" whose evidence is only Skills/Summary is capped at **partial**. This catches the
  keyword-stuffed resume (Rahul) in the sample data.
* Verifier: never search a person's name alone (namesakes!). Without a candidate-provided link, the
  status can't be "verified". *We found this bug in a real run:* the agent matched a stranger's website
  with the same name, and the guardrail fixes it.

**Why a hand-written ReAct loop instead of a prebuilt agent?** It's 20 lines, we control the step cap
(cost), and you can explain every line in the demo.

---

## Step 4: The LangGraph workflow (the heart)
**Files:** `hirelens/graph/state.py`, `hirelens/graph/workflow.py`

**How:**
* **State** (`HiringState`) with **reducers**: `screenings` uses `operator.add`, so 6 parallel screeners
  can append safely; `verifications`/`plans` are merged dicts keyed by candidate.
* **Supervisor** node returns `Command(goto=...)`. It looks at the state and delegates whatever is
  missing: ingest → JD analyst → screeners → ranker → verifiers → human review → planners → scheduler →
  report. Every worker reports back to the supervisor (hub-and-spoke, Module 7).
* **Parallel fan-out with `Send`:** `Command(goto=[Send("screener", {...}) for each candidate])`. Each
  worker gets a private slice (`WorkerInput`), not the whole state.
* **Human-in-the-loop:** `human_review` calls `interrupt(payload)`. LangGraph saves a checkpoint and stops.
  The UI shows the payload. `Command(resume=decision)` continues, and `interrupt()` returns the decision.
* **Durability:** `PostgresSaver` stores a checkpoint after every step (`thread_id = run_id`).

**Why a rule-based supervisor (a likely judge question):**
* A hiring pipeline has a known order. An LLM router would cost a call per hop, could skip steps, and
  makes runs non-reproducible.
* Because it routes from the **state** ("who has no screening yet?"), recovery comes for free: after a
  crash it only delegates what's missing. We proved it by killing a run mid-screening; on resume only 5
  of 6 screeners ran.
* The autonomy lives where judgement is needed: the Verifier picks its own tools.

**Gotcha you must be able to explain:** code *before* `interrupt()` runs again on resume. That's why
`human_review` writes approvals only *after* the interrupt returns.

**Try it:**
```powershell
.venv\Scripts\python cli.py run          # approve in the terminal
.venv\Scripts\python cli.py list
.venv\Scripts\python cli.py resume <run_id>
```

---

## Step 5: External tools and our MCP server
**Files:** `hirelens/agents/tools.py`, `hirelens/mcp_server/scheduling_server.py`, `hirelens/agents/scheduler.py`

**Tools (GitHub REST + Tavily):**
* Timeouts, and retries with backoff **only** on transient errors (timeouts, 5xx). A 404 is never retried.
* Errors come back as `{"error": ...}`, not exceptions, so the LLM can reason ("user not found → unverified").
* `GITHUB_TOKEN` (optional) is sent as an auth header, never in a prompt. With it you get 5000 requests/hour
  instead of 60.

**MCP server `hirelens-scheduler` (FastMCP, like your `helper_server.py`):**
* Tools: `list_open_slots`, `book_interview`, `cancel_interview`.
* **Authentication:** writes need `HIRELENS_MCP_TOKEN` (constant-time compare with `hmac.compare_digest`).
* **Authorization:** `book_interview` refuses any candidate not in the `approvals` table. The rule lives in
  the server, so even a prompt injection inside a resume can't get someone booked.
* **Idempotent:** booking twice returns `already_booked`; slots can't be double-booked.

**Why MCP instead of a Python function?** The calendar becomes a separate service with its own rules,
discoverable by any MCP client (Claude Desktop, Cursor, another agent). The scheduler *discovers* the
tools at runtime (`get_tools()`).

**Try it:** the unit test `test_mcp_server_refuses_unapproved_and_bad_token`.

---

## Step 6: Production engineering
**Files:** `hirelens/db.py`, `hirelens/observability.py`, `hirelens/agents/common.py`, `evals/`, `tests/`

* **Persistent storage:** `runs`, `resumes`, `events`, `token_usage`, `approvals`, `interviews` plus LangGraph checkpoints.
* **Failure handling, 5 layers:** SDK retry → model fallback → `with_retries` per step → record a `failed`
  result instead of crashing → checkpoint resume. Plus `RetryPolicy` on infra nodes.
* **Observability:**
  * `emit()` writes every agent action to Postgres **and** the live LangGraph stream (`get_stream_writer`).
  * `TokenTracker` callback records tokens + latency **per agent** (agent name comes from call metadata).
  * Langfuse traces turn on automatically when `LANGFUSE_*` keys are in `.env` (session = run_id).
  * Log file: `data/runtime/hirelens.log`.
* **Evaluation (Module 5):** `evals/run_evals.py` scores *each stage* against human labels: retrieval hit
  rate, JD concept recall, shortlist precision/recall, pairwise order accuracy, citation grounding,
  keyword-stuffer guard. It pushes the scores to Langfuse if configured. Latest: all 1.00.
* **Unit tests:** chunking, scoring, guardrails (with a fake LLM), supervisor resume logic, MCP auth. No LLM
  quota is used.

**Try it:** `.venv\Scripts\python -m pytest -q` (5 passed).

---

## Step 7: The frontend
**File:** `ui/app.py` (Streamlit)

* **The run executes in a background thread** (`service.start_background`). The page polls Postgres every
  2 s with `@st.fragment(run_every=2)`. *Why:* we first ran the graph inside the page, and a click
  during the run made Streamlit rerun the script and stop the agents mid-run. With a worker thread, refreshing
  or clicking never kills the run.
* Shows: pipeline progress, live agent timeline, a review form (the `interrupt` payload), per-skill
  evidence with resume line numbers, guardrail adjustments, verifier tool calls, booked interviews +
  tailored questions, and tokens/cost per agent.
* A run whose status is "running" but has no live worker (e.g. the app restarted) shows **Resume from
  last checkpoint**.

**Try it:** `.venv\Scripts\streamlit run ui\app.py`, then open http://localhost:8501.

---

## Questions a judge might ask (practise answering out loud)
1. Why LangGraph and not a plain loop? *(checkpoints, interrupts, parallel Send, reducers, resumability)*
2. What happens if Gemini is down mid-run? *(fallback model; then the step is marked failed; then resume)*
3. How do you know the scores are right? *(golden set evals per stage, citation grounding, guardrails, tests)*
4. How do you stop the AI from booking someone the recruiter rejected? *(server-side approval check in MCP)*
5. Why isn't the supervisor an LLM? *(known order, cost, reproducibility, free resumability)*
6. How would you scale to 1,000 resumes? *(worker queue instead of an in-process thread, batch screening,
   a paid tier's higher rate limit, a re-ranker, caching JD profiles)*
7. What about bias? *(scoring only looks at skills evidence; next step is name-blind runs and a fairness audit)*
