"""Agent 4 - Interview Planner: writes questions aimed at THIS candidate's gaps and partial skills,
plus a personal invite message. Runs only for candidates the recruiter approved.

Why target gaps? A generic question list wastes the interview. The screener already told us where the
evidence is thin ("partial"/"none"), so the interview is where a human closes exactly those gaps.
"""
from __future__ import annotations

from ..config import structured_llm
from ..models import InterviewPlan
from .common import agent_config

SYSTEM = """You are a hiring manager preparing a 45-minute technical interview.
Write 4-5 questions: most should probe the PARTIAL/NONE skills and the listed gaps (ask for concrete
past examples or a small design problem), one should go deeper on a strong area to confirm depth.
Then write a short, warm invite message to the candidate (no date/time; the scheduler adds that)."""


def plan_interview(screening: dict, job_title: str, recruiter_note: str = "") -> dict:
    skills = "\n".join(f"- {s['skill']}: {s['level']} ({s['reason']})" for s in screening["skills"])
    plan: InterviewPlan = structured_llm(InterviewPlan, temperature=0.3).invoke(
        [("system", SYSTEM), ("human", f"Role: {job_title}\nCandidate: {screening['name']}\nSkill ratings:\n{skills}\n"
                                       f"Gaps: {'; '.join(screening['gaps']) or 'none'}\n"
                                       f"Recruiter note: {recruiter_note or 'none'}")],
        config=agent_config("interviewer"))
    return {"candidate_id": screening["candidate_id"], **plan.model_dump()}
