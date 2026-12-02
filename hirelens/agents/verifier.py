"""Agent 3 - Verifier: an autonomous TOOL-CALLING agent (ReAct loop) that fact-checks a shortlisted
candidate's claims against the outside world (GitHub, the web).

This is the one agent where the LLM decides WHICH tools to call and in what order, so it is written
as an explicit ReAct loop (Module 4): think -> call tool(s) -> read results -> repeat -> answer.
We cap it at MAX_STEPS so a confused model can't loop forever (and burn the free quota).
"""
from __future__ import annotations

import json

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from ..config import llm, structured_llm
from ..models import Verification
from .common import agent_config
from .tools import VERIFIER_TOOLS

MAX_STEPS = 3
TOOLS = {t.name: t for t in VERIFIER_TOOLS}

SYSTEM = """You verify a job candidate's resume claims using tools. Be efficient: at most 3 tool rounds.
- If a GitHub username is given, check the profile and repos: do languages/projects match the claimed skills?
  Does the account name plausibly match the candidate?
- If no GitHub is given, you may do ONE web search for a distinctive, named artifact from the resume
  (an open-source project, a publication). NEVER search for the person's name alone: namesakes are common
  and a stranger's website is not evidence about this candidate.
- A 'not found' or error result is a finding too: report it, do not retry the same call.
When done, reply with a short plain-text summary of what you found."""


def verify(candidate: dict, screening: dict) -> dict:
    claims = "; ".join(s["skill"] for s in screening["skills"] if s["level"] == "strong") or "none"
    messages = [SystemMessage(SYSTEM), HumanMessage(
        f"Candidate: {candidate['name']}\nGitHub username: {candidate.get('github') or 'not provided'}\n"
        f"Strong claims from the resume: {claims}\nStrengths noted: {'; '.join(screening['strengths'])}")]
    model = llm().bind_tools(VERIFIER_TOOLS)
    tool_log: list[dict] = []

    for _ in range(MAX_STEPS):
        ai = model.invoke(messages, config=agent_config("verifier"))
        messages.append(ai)
        if not ai.tool_calls:                         # the model decided it has enough information
            break
        for call in ai.tool_calls:
            fn = TOOLS.get(call["name"])
            result = fn.invoke(call["args"]) if fn else {"error": f"unknown tool {call['name']}"}
            tool_log.append({"tool": call["name"], "args": call["args"],
                             "ok": not (isinstance(result, dict) and "error" in result)})
            messages.append(ToolMessage(json.dumps(result, default=str)[:3000], tool_call_id=call["id"]))

    # Final step: turn the free-form investigation into a typed verdict the UI can show.
    verdict: Verification = structured_llm(Verification).invoke(
        messages + [HumanMessage("Give your final verdict as structured output. status: verified = external "
                                 "evidence supports the claims; partially_verified = some support; unverified = "
                                 "nothing could be checked; red_flag = evidence contradicts the resume.")],
        config=agent_config("verifier"))
    out = {"candidate_id": candidate["candidate_id"], **verdict.model_dump(), "tool_calls": tool_log}
    # Guardrail in code: without a link the CANDIDATE gave us, identity is unproven, so never "verified".
    if not candidate.get("github") and out["status"] == "verified":
        out["status"] = "partially_verified"
        out["findings"].append("Identity not confirmed: the resume has no profile link to check against.")
    return out
