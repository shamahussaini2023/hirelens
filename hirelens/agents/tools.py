"""External tools the Verifier agent can call: GitHub REST API and Tavily web search.

Tool design rules we follow (Module 4/7):
  * Clear docstrings -> the LLM reads them to decide WHEN to call a tool.
  * Never raise into the LLM: return {"error": "..."} so the agent can read it and adapt
    (e.g. "user not found" -> mark unverified instead of crashing).
  * Timeouts + retries on transient errors (timeouts, 5xx), NOT on 4xx (retrying a 404 is pointless).
  * Authorization: tokens come from .env and are sent as headers; they never appear in prompts.
"""
from __future__ import annotations

import time

import httpx
from langchain_core.tools import tool

from ..config import env
from ..observability import log

GITHUB = "https://api.github.com"


def _get(url: str, params: dict | None = None, attempts: int = 3) -> dict | list:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "hirelens-hackathon"}
    if env("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {env('GITHUB_TOKEN')}"       # 5000 req/h instead of 60
    for i in range(attempts):
        try:
            r = httpx.get(url, params=params, headers=headers, timeout=10)
            if r.status_code == 404:
                return {"error": "not found (404): this GitHub user does not exist"}
            if r.status_code in (401, 403, 429):
                return {"error": f"GitHub refused the request ({r.status_code}): rate limit or bad token"}
            r.raise_for_status()
            return r.json()
        except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
            log.warning("GitHub call failed (%d/%d): %s", i + 1, attempts, exc)
            time.sleep(1.5 * 2 ** i)
    return {"error": "GitHub unreachable after retries"}


@tool
def github_profile(username: str) -> dict:
    """Look up a GitHub user's public profile: name, bio, company, public repo count, followers, account age."""
    data = _get(f"{GITHUB}/users/{username}")
    if isinstance(data, dict) and "error" in data:
        return data
    keys = ("login", "name", "bio", "company", "location", "public_repos", "followers", "created_at", "html_url")
    return {k: data.get(k) for k in keys}


@tool
def github_repos(username: str) -> dict:
    """List a GitHub user's most recently updated public repos with language, stars and description.
    Use it to check whether the skills claimed in a resume show up in real code."""
    data = _get(f"{GITHUB}/users/{username}/repos", params={"sort": "updated", "per_page": 15})
    if isinstance(data, dict):
        return data
    repos = [{"name": r["name"], "language": r.get("language"), "stars": r.get("stargazers_count"),
              "description": (r.get("description") or "")[:120], "updated": r.get("pushed_at", "")[:10]}
             for r in data if not r.get("fork")]
    langs: dict[str, int] = {}
    for r in repos:
        if r["language"]:
            langs[r["language"]] = langs.get(r["language"], 0) + 1
    return {"repos": repos[:10], "language_counts": langs}


@tool
def web_search(query: str) -> dict:
    """Search the public web (Tavily). Use for claims like open-source projects, talks or company names."""
    if not env("TAVILY_API_KEY"):
        return {"error": "web search is not configured (no TAVILY_API_KEY)"}
    try:
        from tavily import TavilyClient

        res = TavilyClient(api_key=env("TAVILY_API_KEY")).search(query, max_results=3)
        return {"results": [{"title": r["title"], "url": r["url"], "snippet": r["content"][:300]}
                            for r in res.get("results", [])]}
    except Exception as exc:
        return {"error": f"web search failed: {str(exc)[:150]}"}


VERIFIER_TOOLS = [github_profile, github_repos, web_search]
