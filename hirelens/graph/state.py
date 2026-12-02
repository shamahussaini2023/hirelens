"""The shared state of one hiring run (one LangGraph thread).

Every node reads this and returns a PARTIAL update. Reducers say how updates merge:
  * no reducer      -> last write wins
  * operator.add    -> lists are appended (parallel screeners each add their result safely)
  * merge_dicts     -> dicts keyed by candidate_id are merged (parallel verifiers / planners)

Postgres stores a snapshot of this state after every step (a checkpoint). That is what makes the
run durable: kill the process at any point and it continues from the last completed step.
"""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict


def merge_dicts(a: dict | None, b: dict | None) -> dict:
    return {**(a or {}), **(b or {})}


class HiringState(TypedDict, total=False):
    run_id: str
    title: str
    jd_text: str
    resumes: list[dict]                                   # candidate_id, name, email, github, filename (+text before ingest)
    indexed: bool
    job: dict                                             # JobProfile as a dict
    screenings: Annotated[list[dict], operator.add]       # one per candidate, appended in parallel
    shortlist: list[str]                                  # candidate_ids proposed by the ranker
    verifications: Annotated[dict, merge_dicts]           # candidate_id -> verdict
    review: dict                                          # the recruiter's decision {approved, note, reviewer}
    plans: Annotated[dict, merge_dicts]                   # candidate_id -> interview plan
    bookings: list[dict]
    errors: Annotated[list[str], operator.add]


class WorkerInput(TypedDict, total=False):
    """What a fanned-out worker receives via Send (a private slice, not the whole state)."""
    run_id: str
    candidate: dict
    job: dict
    screening: dict
    note: str
