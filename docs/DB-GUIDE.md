# Looking inside the HireLens database

HireLens keeps everything in one Postgres database, running in the `hirelens-postgres` Docker container.
Being able to query it is useful for debugging, for the demo ("here is the durable state"), and for
answering judge questions like "where are the checkpoints?".

Connection details (local dev only, set in `docker-compose.yml`):
host `localhost`, port `5433`, database `hirelens`, user `hirelens`, password `hirelens`.
We use port 5433 instead of the usual 5432 so it can't clash with another Postgres on your PC.

## Option 1: psql inside the container (nothing to install)
```powershell
docker exec -it hirelens-postgres psql -U hirelens -d hirelens
```
*Why it works:* the Postgres image already includes `psql`. `docker exec -it` opens a terminal inside the
container, so you need no local client and no password (inside the container you're trusted).

Useful psql commands: `\dt` lists tables, `\d runs` shows a table's columns, `\x` toggles vertical output
(good for wide rows), `\q` quits.

## Option 2: a GUI in VS Code
1. Install the **PostgreSQL** extension (by Microsoft) from the Extensions panel.
2. Add a connection: server `localhost`, port `5433`, user `hirelens`, password `hirelens`, database `hirelens`.
3. Browse the tables, right-click to select the top 1000 rows, or open `docs/queries.sql` and run a query.

pgAdmin or DBeaver work the same way with those connection details.

## What each table holds
| Table | Written by | Holds |
|---|---|---|
| `runs` | service.py | one row per hiring run (= LangGraph `thread_id`), status, final result JSON |
| `resumes` | ingest node | raw resume text plus parsed name/email/GitHub |
| `events` | `emit()` in every agent | the agent timeline the UI shows |
| `token_usage` | `TokenTracker` callback | every LLM call: agent, model, tokens, latency |
| `approvals` | human_review node | who the recruiter approved (the MCP server checks this before booking) |
| `interviews` | MCP scheduling server | booked interviews + queued invite text |
| `checkpoints`, `checkpoint_writes`, `checkpoint_blobs` | LangGraph `PostgresSaver` | the saved graph state after every step, which is what makes resume possible |

## Handy queries
See `docs/queries.sql` for 11 tested queries. To run the whole file in one go:
```powershell
Get-Content docs\queries.sql | docker exec -i hirelens-postgres psql -U hirelens -d hirelens -v run="'8dc4c51ce388'"
```
A few favourites:

```sql
-- runs, newest first
SELECT id, status, title, created_at FROM runs ORDER BY created_at DESC;

-- the agent timeline of one run (replace the id)
SELECT ts, agent, kind, message FROM events WHERE run_id = '8dc4c51ce388' ORDER BY id;

-- token usage and latency per agent for one run
SELECT agent, count(*) AS calls, sum(input_tokens) AS tokens_in, sum(output_tokens) AS tokens_out,
       round(avg(latency_ms)) AS avg_ms
FROM token_usage WHERE run_id = '8dc4c51ce388' GROUP BY agent ORDER BY agent;

-- how many checkpoints LangGraph saved per run (one per step)
SELECT thread_id, count(*) AS checkpoints FROM checkpoints GROUP BY thread_id;
```

Checkpoint state is stored in a compact binary format, so read it from Python rather than SQL:
```powershell
.venv\Scripts\python -c "from hirelens import service; import json; v=service.state('8dc4c51ce388')['values']; print(json.dumps(v['shortlist']), v['review'])"
```

**Careful:** use only `SELECT` here. Editing or deleting rows by hand (especially the checkpoint tables)
can break a run's ability to resume.
