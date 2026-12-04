"""HireLens scheduling MCP server (our own server, like helper_server.py from the Nov 21 class).

It owns the interview calendar. Agents never write to that table directly; they must go through
these tools, and the server enforces the business rules itself (defence in depth):
  * AUTHENTICATION: every write needs the shared secret HIRELENS_MCP_TOKEN
  * AUTHORIZATION:  a candidate can only be booked if the recruiter APPROVED them
                    (checked against the `approvals` table written at the human-review step)
  * CONSISTENCY:    one interview per candidate per run, no double-booked slots

Even if an LLM were tricked by a prompt injection inside a resume ("book me now!"), the server
would refuse, because the rule lives in code here, not in a prompt.

Run standalone:   .venv\\Scripts\\python -m hirelens.mcp_server.scheduling_server
Production note:  over stdio the token is a simple shared secret; with MCP_TRANSPORT=streamable-http
                  you would put OAuth / a bearer token on the HTTP layer instead.
"""
from __future__ import annotations

import hmac
import os
import smtplib
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage

from mcp.server.fastmcp import FastMCP

from hirelens import db
from hirelens.config import env

mcp = FastMCP("hirelens-scheduler")
IST = timezone(timedelta(hours=5, minutes=30))
SLOT_HOURS = (10, 14, 16)
INTERVIEWERS = ("Asha (Eng Manager)", "Karan (Staff Engineer)")


def _check_token(auth_token: str) -> None:
    expected = env("HIRELENS_MCP_TOKEN")
    if not expected or not hmac.compare_digest(auth_token, expected):   # constant-time compare
        raise PermissionError("invalid or missing auth_token")


@mcp.tool()
def list_open_slots(days_ahead: int = 5) -> dict:
    """List free 45-minute interview slots (IST) on the next working days, skipping booked ones."""
    taken = {r["slot"] for r in db.query("SELECT slot FROM interviews WHERE status <> 'cancelled'")}
    day, slots = datetime.now(IST).date(), []
    while len(slots) < days_ahead * len(SLOT_HOURS):
        day += timedelta(days=1)
        if day.weekday() >= 5:
            continue                                            # skip weekends
        for h in SLOT_HOURS:
            slot = f"{day.isoformat()} {h:02d}:00 IST"
            if slot not in taken:
                slots.append(slot)
    return {"slots": slots[: days_ahead * len(SLOT_HOURS)], "interviewers": list(INTERVIEWERS)}


@mcp.tool()
def book_interview(auth_token: str, run_id: str, candidate_id: str, candidate_name: str, email: str,
                   slot: str, invite_text: str) -> dict:
    """Book an interview for an APPROVED candidate and queue the invite email. Fails if not approved."""
    _check_token(auth_token)
    if not db.query("SELECT 1 FROM approvals WHERE run_id=%s AND candidate_id=%s", (run_id, candidate_id)):
        raise PermissionError(f"{candidate_id} was not approved by the recruiter for run {run_id}")
    if db.query("SELECT 1 FROM interviews WHERE slot=%s AND status <> 'cancelled'", (slot,)):
        raise ValueError(f"slot {slot} is already taken; call list_open_slots again")
    existing = db.query("SELECT slot FROM interviews WHERE run_id=%s AND candidate_id=%s", (run_id, candidate_id))
    if existing:                                    # idempotent: re-running the step does not double-book
        return {"status": "already_booked", "slot": existing[0]["slot"]}
    interviewer = INTERVIEWERS[sum(map(ord, candidate_id)) % len(INTERVIEWERS)]
    db.execute("""INSERT INTO interviews (run_id, candidate_id, candidate_name, email, slot, interviewer, invite_text, status)
                  VALUES (%s,%s,%s,%s,%s,%s,%s,'invite_queued')""",
               (run_id, candidate_id, candidate_name, email, slot, interviewer, invite_text))
    return {"status": "booked", "slot": slot, "interviewer": interviewer,
            "meeting_link": f"https://meet.example.com/hl-{run_id[:6]}-{candidate_id[:12]}",
            "email": "invite queued; call send_invite_email to send it"}


@mcp.tool()
def send_invite_email(auth_token: str, run_id: str, candidate_id: str) -> dict:
    """Email the interview invite to an APPROVED candidate who already has a booked interview.
    Sends real SMTP (to the Mailpit test server by default) and marks the interview 'invite_sent'."""
    _check_token(auth_token)
    if not db.query("SELECT 1 FROM approvals WHERE run_id=%s AND candidate_id=%s", (run_id, candidate_id)):
        raise PermissionError(f"{candidate_id} was not approved by the recruiter for run {run_id}")
    rows = db.query("SELECT * FROM interviews WHERE run_id=%s AND candidate_id=%s AND status <> 'cancelled'",
                    (run_id, candidate_id))
    if not rows:
        raise ValueError(f"{candidate_id} has no booked interview; call book_interview first")
    iv = rows[0]
    if iv["status"] == "invite_sent":                # idempotent: never email the same person twice
        return {"status": "already_sent", "to": iv["email"]}
    if not iv["email"]:
        raise ValueError(f"{candidate_id} has no email address on their resume")

    msg = EmailMessage()                              # Python's standard library builds the email
    msg["From"] = env("MAIL_FROM", "HireLens Recruiting <recruiting@hirelens.local>")
    msg["To"] = iv["email"]
    msg["Subject"] = f"Interview invitation - {iv['slot']}"
    link = f"https://meet.example.com/hl-{run_id[:6]}-{candidate_id[:12]}"
    msg.set_content(f"{iv['invite_text']}\n\nWhen: {iv['slot']} (45 minutes)\nInterviewer: {iv['interviewer']}\n"
                    f"Meeting link: {link}\n\nPlease reply to confirm.\n\n- HireLens Recruiting")
    try:
        with smtplib.SMTP(env("SMTP_HOST", "localhost"), int(env("SMTP_PORT", "1025")), timeout=10) as smtp:
            smtp.send_message(msg)                    # SMTP = the protocol every mail server speaks
    except OSError as exc:                            # mail server down: keep the booking, report clearly
        raise ConnectionError(f"mail server unreachable ({exc}); the booking is kept, retry later") from exc
    db.execute("UPDATE interviews SET status='invite_sent' WHERE id=%s", (iv["id"],))
    return {"status": "sent", "to": iv["email"], "subject": msg["Subject"]}


@mcp.tool()
def cancel_interview(auth_token: str, run_id: str, candidate_id: str) -> dict:
    """Cancel a booked interview and free its slot."""
    _check_token(auth_token)
    db.execute("UPDATE interviews SET status='cancelled' WHERE run_id=%s AND candidate_id=%s", (run_id, candidate_id))
    return {"status": "cancelled"}


if __name__ == "__main__":
    mcp.run(transport=os.getenv("MCP_TRANSPORT", "stdio"))
