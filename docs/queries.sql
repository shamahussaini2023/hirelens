-- HireLens: read-only queries. Pick a run id from query 1.
-- In psql, set it once:   \set run '8dc4c51ce388'   (then :'run' below fills it in).
-- In a GUI (VS Code / pgAdmin), replace :'run' with the id in quotes, e.g. '8dc4c51ce388'.

-- 1. All runs, newest first
SELECT id, status, title, created_at, updated_at FROM runs ORDER BY created_at DESC;

-- 2. Run status counts
SELECT status, count(*) FROM runs GROUP BY status;

-- 3. Candidates (resumes) in a run
SELECT candidate_id, name, email, github, filename FROM resumes WHERE run_id = :'run';

-- 4. Agent timeline of a run
SELECT ts, agent, kind, message FROM events WHERE run_id = :'run' ORDER BY id;

-- 5. Only the errors, across all runs
SELECT run_id, ts, agent, message FROM events WHERE kind = 'error' ORDER BY ts DESC;

-- 6. Screening scores logged by the screener (score lives in the event's JSON data)
SELECT data->>'candidate_id' AS candidate, (data->>'score')::int AS score, data->'flags' AS guardrail_flags
FROM events WHERE run_id = :'run' AND agent = 'screener' AND data ? 'score'
ORDER BY score DESC;

-- 7. Tokens, calls and latency per agent for a run
SELECT agent, model, count(*) AS calls, sum(input_tokens) AS tokens_in, sum(output_tokens) AS tokens_out,
       round(avg(latency_ms)) AS avg_latency_ms
FROM token_usage WHERE run_id = :'run' GROUP BY agent, model ORDER BY agent;

-- 8. Tokens per run (cost overview)
SELECT run_id, count(*) AS calls, sum(input_tokens + output_tokens) AS total_tokens
FROM token_usage GROUP BY run_id ORDER BY total_tokens DESC;

-- 9. Recruiter approvals
SELECT run_id, candidate_id, approved_by, note, ts FROM approvals ORDER BY ts DESC;

-- 10. Booked interviews (the MCP server's calendar)
SELECT run_id, candidate_name, slot, interviewer, status FROM interviews ORDER BY slot;

-- 11. LangGraph checkpoints saved per run (one per graph step)
SELECT thread_id, count(*) AS checkpoints FROM checkpoints GROUP BY thread_id ORDER BY checkpoints DESC;
