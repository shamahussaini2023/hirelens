"""Agent 5 - Scheduler: an MCP CLIENT that books interviews through our scheduling MCP server.

Why MCP instead of a plain Python function? The calendar is a separate service with its own rules
(auth, approval check, no double booking). MCP gives us a standard, discoverable tool interface:
the same server could be used by Claude Desktop, Cursor, or a different agent framework tomorrow.

This agent is deterministic (no LLM): the decision "who to book" was already made by the recruiter.
Using an LLM here would add cost and risk without adding judgement. The LLM-written part (the
invite text) comes from the Interview Planner.
"""
from __future__ import annotations

import asyncio
import json
import sys

from langchain_mcp_adapters.client import MultiServerMCPClient

from ..config import ROOT, env


def _client() -> MultiServerMCPClient:
    return MultiServerMCPClient({
        "scheduler": {
            "transport": "stdio",
            "command": sys.executable,                     # the project's venv python
            "args": ["-m", "hirelens.mcp_server.scheduling_server"],
            "cwd": str(ROOT),
        }
    })


def _parse(result) -> dict:
    """MCP tool results arrive as content blocks; pull the JSON payload out."""
    if isinstance(result, dict):
        return result
    if isinstance(result, list):
        for block in result:
            text = block.get("text") if isinstance(block, dict) else getattr(block, "text", None)
            if text:
                try:
                    return json.loads(text)
                except json.JSONDecodeError:
                    return {"message": text}
    if isinstance(result, str):
        try:
            return json.loads(result)
        except json.JSONDecodeError:
            return {"message": result}
    return {"message": str(result)}


async def _call(tool, args: dict) -> dict:
    """Call an MCP tool and turn a server-side refusal into a Python exception.
    The adapter returns tool errors as plain text ("Error executing tool ..."), not as an
    exception, so without this check a refused booking would look like a success."""
    res = _parse(await tool.ainvoke(args))
    msg = res.get("message", "")
    if "status" not in res and (msg.startswith("Error") or "error" in msg.lower()):
        raise RuntimeError(msg.removeprefix("Error executing tool ").strip())
    return res


async def _book_all(run_id: str, people: list[dict]) -> list[dict]:
    tools = {t.name: t for t in await _client().get_tools()}       # discovery: ask the server what it offers
    slots = _parse(await tools["list_open_slots"].ainvoke({"days_ahead": 5}))["slots"]
    out = []
    for person, slot in zip(people, slots):
        try:
            res = await _call(tools["book_interview"], {
                "auth_token": env("HIRELENS_MCP_TOKEN"), "run_id": run_id,
                "candidate_id": person["candidate_id"], "candidate_name": person["name"],
                "email": person.get("email") or "", "slot": slot, "invite_text": person["invite_message"]})
            booking = {"candidate_id": person["candidate_id"], "name": person["name"], **res}
        except Exception as exc:                      # the server refused (auth/approval) or failed
            out.append({"candidate_id": person["candidate_id"], "name": person["name"],
                        "status": "failed", "error": str(exc)[:300]})
            continue
        booking.update(await _send_invite(tools, run_id, person["candidate_id"]))
        out.append(booking)
    return out


async def _send_invite(tools: dict, run_id: str, candidate_id: str) -> dict:
    """Second MCP call: email the invite. A mail failure must NOT undo the booking, so we
    record it as email_status='failed' and move on (the recruiter can resend later)."""
    try:
        res = await _call(tools["send_invite_email"], {
            "auth_token": env("HIRELENS_MCP_TOKEN"), "run_id": run_id, "candidate_id": candidate_id})
        return {"email_status": res.get("status", "sent"), "email_to": res.get("to", "")}
    except Exception as exc:
        return {"email_status": "failed", "email_error": str(exc)[:300]}


def book_interviews(run_id: str, people: list[dict]) -> list[dict]:
    return asyncio.run(_book_all(run_id, people))
