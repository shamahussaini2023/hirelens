"""Pydantic schemas = the contracts between agents.

Why typed outputs instead of free text? The next agent (and the UI) must READ the previous agent's
result reliably. `with_structured_output(Schema)` makes Gemini return JSON that Pydantic validates;
a malformed answer raises an error, which triggers retry / model fallback instead of silent garbage.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# ---------- JD analyst ----------
class Skill(BaseModel):
    name: str = Field(description="Short skill name, e.g. 'LangGraph' or 'Kubernetes'")
    synonyms: list[str] = Field(default_factory=list,
                                description="2-5 related terms a resume might use instead (for query expansion)")


class JobProfile(BaseModel):
    title: str
    seniority: Literal["intern", "junior", "mid", "senior", "lead"] = "mid"
    must_have: list[Skill] = Field(description="3-6 non-negotiable skills")
    nice_to_have: list[Skill] = Field(default_factory=list, description="0-4 bonus skills")
    min_years: int = Field(0, description="Minimum years of relevant experience, 0 if not stated")
    summary: str = Field(description="One sentence: what this person will do")


# ---------- Screener ----------
class SkillMatch(BaseModel):
    skill: str
    level: Literal["strong", "partial", "none"] = Field(
        description="strong = clear hands-on evidence; partial = mentioned/adjacent; none = no evidence")
    evidence_ids: list[str] = Field(default_factory=list,
                                    description="IDs like 'E2' of the evidence snippets that support this; [] if none")
    reason: str = Field(description="One short sentence")


class ScreenResult(BaseModel):
    skills: list[SkillMatch]
    years_experience: float = Field(description="Estimated total years of relevant experience")
    strengths: list[str] = Field(description="2-3 bullet strengths")
    gaps: list[str] = Field(description="0-3 concrete gaps vs. the job")


# ---------- Verifier ----------
class Verification(BaseModel):
    status: Literal["verified", "partially_verified", "unverified", "red_flag"]
    findings: list[str] = Field(description="What the external checks showed, one fact per item")
    sources: list[str] = Field(default_factory=list, description="URLs that were checked")


# ---------- Interview planner ----------
class InterviewQuestion(BaseModel):
    question: str
    targets: str = Field(description="Which skill or gap this probes")


class InterviewPlan(BaseModel):
    questions: list[InterviewQuestion] = Field(description="4-5 tailored questions")
    invite_message: str = Field(description="A short, warm 3-4 sentence interview invitation for the candidate")
