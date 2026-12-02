"""Agent 1 - JD Analyst: job description text -> structured JobProfile.

Why an agent for this? Everything downstream depends on it: the screener searches resumes for
these skills (with the synonyms as query expansion) and scores against them. Doing it ONCE per
run, not once per candidate, also means every candidate is judged against the same yardstick.
"""
from __future__ import annotations

from ..config import structured_llm
from ..models import JobProfile
from .common import agent_config

SYSTEM = """You are a senior technical recruiter. Extract a precise hiring profile from the job description.
Rules:
- must_have: only requirements the JD states as required (3-6). nice_to_have: the bonus items (0-4).
- Merge overlapping items into one skill with a short name.
- For each skill give 2-5 synonyms or concrete tools a resume might mention instead
  (e.g. 'Vector databases' -> ['Qdrant', 'Pinecone', 'pgvector', 'embeddings']).
- min_years: the number of years stated, else 0."""


def analyze_job(jd_text: str) -> JobProfile:
    return structured_llm(JobProfile).invoke(
        [("system", SYSTEM), ("human", jd_text)], config=agent_config("jd_analyst"))
