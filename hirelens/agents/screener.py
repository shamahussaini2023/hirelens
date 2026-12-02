"""Agent 2 - Screener: scores ONE candidate against the JobProfile using RAG evidence.

Flow for one candidate (this node runs in parallel for every candidate via LangGraph Send):
  1. RETRIEVE  for each skill: hybrid search in this candidate's resume (skill + synonyms)
  2. AUGMENT   give the LLM numbered evidence snippets E1..En (with section + line numbers)
  3. GENERATE  the LLM rates each skill strong/partial/none and must cite evidence IDs
  4. GUARDRAIL we check the citations in code (an LLM can invent IDs or over-rate keywords)
  5. SCORE     the final 0-100 score is computed in Python from the ratings, not by the LLM

Why compute the score in code? LLM numbers drift ("78" vs "81" for the same resume). Deterministic
weights make rankings reproducible and explainable: "70% must-haves, 20% nice-to-haves, 10% years".
"""
from __future__ import annotations

from ..config import structured_llm
from ..models import JobProfile, ScreenResult
from ..rag.index import hybrid_search
from .common import agent_config

LEVEL_POINTS = {"strong": 1.0, "partial": 0.4, "none": 0.0}
WEAK_SECTIONS = {"Skills", "Technical Skills", "Header", "Summary"}   # claims, not proof

SYSTEM = """You are a rigorous technical screener. Rate the candidate ONLY from the evidence snippets given.
For every skill in the job profile output one rating:
- strong: an Experience/Projects snippet shows hands-on, concrete use (what they built, scale, outcome)
- partial: only listed in Skills/Summary, used in a hobby/tutorial, or an adjacent technology
- none: no snippet supports it
Use the EXACT skill names from the job profile. Cite the snippet IDs (e.g. "E3") you used. Never cite an ID that does not exist. Never invent facts.
years_experience: estimate total relevant professional years from the dates in the snippets."""


def _collect_evidence(run_id: str, candidate_id: str, job: JobProfile) -> dict[str, dict]:
    evidence: dict[str, dict] = {}
    seen: dict[str, str] = {}
    for skill in job.must_have + job.nice_to_have:
        queries = [skill.name, *skill.synonyms][:5]                  # query expansion
        for hit in hybrid_search(run_id, candidate_id, queries, k=2):
            if hit["chunk_id"] not in seen:
                eid = f"E{len(evidence) + 1}"
                seen[hit["chunk_id"]] = eid
                evidence[eid] = hit
    return evidence


def _match(skills: list[dict], name: str) -> dict | None:
    """Find the LLM's rating for a job skill (exact name first, then a loose contains-match)."""
    n = name.lower()
    return (next((s for s in skills if s["skill"].lower() == n), None)
            or next((s for s in skills if n in s["skill"].lower() or s["skill"].lower() in n), None))


def score(skills: list[dict], job: JobProfile, years: float) -> int:
    def mean(group) -> float:
        vals = [LEVEL_POINTS[(_match(skills, sk.name) or {"level": "none"})["level"]] for sk in group]
        return sum(vals) / len(vals) if vals else 1.0
    years_score = min(1.0, years / job.min_years) if job.min_years else 1.0
    return round(100 * (0.7 * mean(job.must_have) + 0.2 * mean(job.nice_to_have) + 0.1 * years_score))


def screen(run_id: str, candidate: dict, job: JobProfile) -> dict:
    evidence = _collect_evidence(run_id, candidate["candidate_id"], job)
    snippets = "\n\n".join(f"{eid} ({e['section']}, lines {e['line_start']}-{e['line_end']}):\n{e['text']}"
                           for eid, e in evidence.items()) or "(no evidence found)"
    profile = "\n".join([f"Role: {job.title} ({job.seniority}), min {job.min_years} years",
                         "Must have: " + "; ".join(s.name for s in job.must_have),
                         "Nice to have: " + "; ".join(s.name for s in job.nice_to_have)])
    result: ScreenResult = structured_llm(ScreenResult).invoke(
        [("system", SYSTEM), ("human", f"JOB PROFILE\n{profile}\n\nCANDIDATE: {candidate['name']}\n\n"
                                       f"EVIDENCE SNIPPETS\n{snippets}")],
        config=agent_config("screener"))

    # ---- guardrails: verify the LLM's citations in code ----
    skills, flags = [], []
    for m in result.skills:
        valid = [e for e in m.evidence_ids if e in evidence]
        if len(valid) < len(m.evidence_ids):
            flags.append(f"{m.skill}: dropped invented citation(s) {set(m.evidence_ids) - set(valid)}")
        level = m.level
        if level != "none" and not valid:
            level = "none"                                        # no proof -> no credit
            flags.append(f"{m.skill}: rated {m.level} without evidence -> none")
        elif level == "strong" and all(evidence[e]["section"] in WEAK_SECTIONS for e in valid):
            level = "partial"                                     # keyword stuffing guard
            flags.append(f"{m.skill}: only listed in Skills/Summary -> partial")
        skills.append({"skill": m.skill, "level": level, "reason": m.reason,
                       "evidence": [{"id": e, "section": evidence[e]["section"], "lines":
                                     f"{evidence[e]['line_start']}-{evidence[e]['line_end']}",
                                     "text": evidence[e]["text"]} for e in valid]})

    return {
        "candidate_id": candidate["candidate_id"], "name": candidate["name"], "email": candidate.get("email"),
        "github": candidate.get("github"), "status": "ok",
        "score": score(skills, job, result.years_experience),
        "years_experience": result.years_experience, "skills": skills,
        "strengths": result.strengths, "gaps": result.gaps, "guardrail_flags": flags,
        "evidence_count": len(evidence),
    }
