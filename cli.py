"""Command-line runner (handy for testing and for the durability demo).

  .venv\\Scripts\\python cli.py run              # sample JD + 6 resumes, asks you to approve in the terminal
  .venv\\Scripts\\python cli.py run --auto       # auto-approve the shortlist (for evals / smoke tests)
  .venv\\Scripts\\python cli.py list             # past runs and their status
  .venv\\Scripts\\python cli.py resume <run_id>  # continue a crashed or paused run from its checkpoint
"""
from __future__ import annotations

import argparse
import json

from hirelens import db, service


def show(events) -> None:
    for e in events:
        print(f"  [{e.get('agent', '?'):>12}] {e.get('message')}")


def approve_interactively(run_id: str, auto: bool) -> None:
    st = service.state(run_id)
    while st["interrupt"]:
        payload = st["interrupt"]
        print("\n=== HUMAN REVIEW ===")
        for c in payload["candidates"]:
            star = "*" if c["candidate_id"] in payload["shortlist"] else " "
            print(f" {star} {c['candidate_id']:<16} score {c['score']:>3}  verification: {c['verification']}")
        if auto:
            chosen, note = payload["shortlist"], "auto-approved by CLI"
        else:
            raw = input("Approve which ids? (comma separated, Enter = the * shortlist): ").strip()
            chosen = [x.strip() for x in raw.split(",") if x.strip()] or payload["shortlist"]
            note = input("Note for the interview planner (optional): ").strip()
        show(service.approve(run_id, chosen, note, reviewer="cli"))
        st = service.state(run_id)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--auto", action="store_true")
    sub.add_parser("list")
    rs = sub.add_parser("resume")
    rs.add_argument("run_id")
    rs.add_argument("--auto", action="store_true")
    args = ap.parse_args()

    if args.cmd == "list":
        for row in db.list_runs():
            print(row["id"], row["status"], row["created_at"].strftime("%Y-%m-%d %H:%M"), row["title"])
        return
    if args.cmd == "run":
        jd, files = service.sample_files()
        run_id, inp = service.new_run("Sample: Senior AI Engineer", jd, files)
        print(f"run_id = {run_id}")
        show(service.stream(run_id, inp))
    else:
        run_id = args.run_id
        if not service.state(run_id)["interrupt"]:
            show(service.resume(run_id))
    approve_interactively(run_id, getattr(args, "auto", False))
    print("\nTokens per agent:")
    for row in db.token_summary(run_id):
        print(" ", json.dumps(row, default=str))


if __name__ == "__main__":
    main()
