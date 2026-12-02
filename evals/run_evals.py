"""HireLens evaluation suite (Module 5: evaluate EACH step of the pipeline, not just the final answer).

  .venv\\Scripts\\python evals\\run_evals.py                 # evaluate the latest completed sample run
  .venv\\Scripts\\python evals\\run_evals.py --run <run_id>  # evaluate a specific run
  .venv\\Scripts\\python evals\\run_evals.py --fresh         # start a new sample run first (uses LLM quota)

What is measured, and why each one matters:
  retrieval_hit_rate   RAG: does hybrid search return the chunk that holds the known fact?      (no LLM)
  jd_concept_recall    JD Analyst: did it extract every must-have concept from the JD?
  shortlist_precision  Ranking: share of the shortlist that the golden labels call 'strong'/'maybe'
  strong_recall        Ranking: share of truly strong candidates that made the shortlist
  order_accuracy       Ranking: for every (better-label, worse-label) pair, is the better one scored higher?
  citation_grounding   Screener: share of cited evidence that really comes from THAT candidate's resume
  stuffer_guard        Guardrail: keyword-stuffed resumes get no 'strong' skill
Results are saved to evals/results/<run_id>.json, and pushed to Langfuse as scores when keys are set.
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hirelens import db, service                       # noqa: E402
from hirelens.config import env                          # noqa: E402
from hirelens.rag.index import hybrid_search             # noqa: E402

HERE = Path(__file__).resolve().parent
GOLD = json.loads((HERE / "golden.json").read_text(encoding="utf-8"))
RANK = {"strong": 2, "maybe": 1, "weak": 0}


def latest_sample_run() -> str:
    rows = db.query("SELECT id FROM runs WHERE status='completed' AND title LIKE 'Sample%%' ORDER BY created_at DESC LIMIT 1")
    if not rows:
        sys.exit("No completed sample run yet: run `python cli.py run --auto` or use --fresh.")
    return rows[0]["id"]


def evaluate(run_id: str) -> dict:
    v = service.state(run_id)["values"]
    labels = GOLD["labels"]
    scores: dict[str, float] = {}
    details: dict[str, list] = {}

    # 1) retrieval (deterministic)
    hits = []
    for case in GOLD["retrieval_cases"]:
        got = hybrid_search(run_id, case["candidate"], case["queries"], k=3)
        ok = any(case["must_contain"].lower() in h["text"].lower() for h in got)
        hits.append(ok)
        details.setdefault("retrieval_misses", []).extend([] if ok else [case])
    scores["retrieval_hit_rate"] = sum(hits) / len(hits)

    # 2) JD analyst
    job = v["job"]
    extracted = " ".join([s["name"] + " " + " ".join(s["synonyms"]) for s in job["must_have"]]).lower()
    found = [any(word in extracted for word in concept) for concept in GOLD["jd_must_have_concepts"]]
    scores["jd_concept_recall"] = sum(found) / len(found)

    # 3) ranking
    screened = {s["candidate_id"]: s for s in v["screenings"]}
    shortlist = v["shortlist"]
    strong = [c for c, lab in labels.items() if lab == "strong"]
    scores["shortlist_precision"] = (sum(labels.get(c) in ("strong", "maybe") for c in shortlist) / len(shortlist)
                                     if shortlist else 0.0)
    scores["strong_recall"] = sum(c in shortlist for c in strong) / len(strong)
    pairs = [(a, b) for a, b in product(labels, labels) if RANK[labels[a]] > RANK[labels[b]]
             and a in screened and b in screened]
    correct = [screened[a]["score"] > screened[b]["score"] for a, b in pairs]
    scores["order_accuracy"] = sum(correct) / len(correct) if correct else 0.0
    details["order_mistakes"] = [f"{a} ({screened[a]['score']}) <= {b} ({screened[b]['score']})"
                                 for (a, b), ok in zip(pairs, correct) if not ok]

    # 4) citation grounding: every evidence snippet must be text from that candidate's own resume
    resumes = {r["candidate_id"]: r["text"] for r in
               db.query("SELECT candidate_id, text FROM resumes WHERE run_id=%s", (run_id,))}
    total = grounded = 0
    for cid, s in screened.items():
        for sk in s.get("skills", []):
            for e in sk["evidence"]:
                total += 1
                body = e["text"].split("] ", 1)[-1]                 # strip the "[Section]" context prefix
                grounded += body.strip()[:80] in resumes.get(cid, "")
    scores["citation_grounding"] = grounded / total if total else 0.0

    # 5) guardrail
    stuffers = GOLD["keyword_stuffers"]
    scores["stuffer_guard"] = sum(all(sk["level"] != "strong" for sk in screened[c]["skills"])
                                  for c in stuffers if c in screened) / len(stuffers)

    tokens = db.token_summary(run_id)
    result = {"run_id": run_id, "scores": {k: round(x, 3) for k, x in scores.items()}, "details": details,
              "llm_calls": sum(int(t["calls"]) for t in tokens),
              "tokens": sum(int(t["input_tokens"] or 0) + int(t["output_tokens"] or 0) for t in tokens)}
    return result


def push_to_langfuse(result: dict) -> None:
    if not (env("LANGFUSE_PUBLIC_KEY") and env("LANGFUSE_SECRET_KEY")):
        return
    try:
        from langfuse import get_client

        lf = get_client()
        for name, value in result["scores"].items():
            lf.create_score(name=f"eval.{name}", value=value, session_id=result["run_id"], data_type="NUMERIC")
        lf.flush()
        print("Scores pushed to Langfuse (session = run_id).")
    except Exception as exc:
        print("Langfuse push skipped:", exc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    if args.fresh:
        jd, files = service.sample_files()
        run_id, inp = service.new_run("Sample: eval run", jd, files)
        for _ in service.stream(run_id, inp):
            pass
        st = service.state(run_id)
        if st["interrupt"]:
            for _ in service.approve(run_id, st["interrupt"]["shortlist"], "eval auto-approve", "evals"):
                pass
    else:
        run_id = args.run or latest_sample_run()
    result = evaluate(run_id)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / f"{run_id}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nEval results for run {run_id}")
    for k, x in result["scores"].items():
        print(f"  {k:<22} {x:.2f}  {'PASS' if x >= 0.8 else 'CHECK'}")
    print(f"  llm_calls={result['llm_calls']} tokens={result['tokens']}")
    for k, items in result["details"].items():
        for it in items:
            print(f"  ! {k}: {it}")
    push_to_langfuse(result)


if __name__ == "__main__":
    main()
