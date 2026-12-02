"""Central settings: reads .env once and builds the LLM and embedding models.

Why one place? Every agent needs "an LLM" and the RAG layer needs "an embedder".
Changing a model, a key or the rate limit should be a one-line change, not 6 files.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent          # ...\hirelens (project root)
DATA = ROOT / "data"
RUNTIME = DATA / "runtime"                              # uploads, local caches (git-ignored)
RUNTIME.mkdir(parents=True, exist_ok=True)

# 1) hirelens\.env  2) course-labs\.env as a fallback, so keys you already pasted there just work.
#    First non-empty value wins; real environment variables always win over files.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")   # harmless Windows warning on model download
for env_file in (ROOT / ".env", ROOT.parent / "course-labs" / ".env"):
    for name, value in dotenv_values(env_file).items():
        if value and value.strip() and not os.environ.get(name):
            os.environ[name] = value.strip()


def env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


LLM_MODEL = env("LLM_MODEL") or env("MODEL") or "gemini-3.1-flash-lite"
LLM_FALLBACK_MODEL = env("LLM_FALLBACK_MODEL", "gemini-3.5-flash")
LLM_RPM = float(env("LLM_RPM", "12"))
DATABASE_URL = env("DATABASE_URL", "postgresql://hirelens:hirelens@localhost:5433/hirelens")
QDRANT_URL = env("QDRANT_URL", "http://localhost:6335")
COLLECTION = "hirelens_resumes"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"                   # 384-dim, local, free, ~70 MB once


@lru_cache
def _rate_limiter():
    """ONE shared limiter for every agent. The free Gemini tier allows a few requests per minute;
    spacing calls out is cheaper than hitting 429 and retrying."""
    from langchain_core.rate_limiters import InMemoryRateLimiter

    return InMemoryRateLimiter(requests_per_second=LLM_RPM / 60, check_every_n_seconds=0.2, max_bucket_size=2)


def _gemini(model: str, temperature: float):
    from langchain_google_genai import ChatGoogleGenerativeAI

    key = env("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is missing: paste it into hirelens\\.env (or course-labs\\.env).")
    return ChatGoogleGenerativeAI(model=model, google_api_key=key, temperature=temperature,
                                  max_retries=3,                  # SDK-level retry with backoff
                                  timeout=60, rate_limiter=_rate_limiter())


def llm(temperature: float = 0.0):
    """Main model only (used where we need .bind_tools on a single model)."""
    return _gemini(LLM_MODEL, temperature)


def structured_llm(schema, temperature: float = 0.0):
    """LLM that must answer in `schema` (a Pydantic model), with an automatic backup model.

    with_fallbacks = if the primary call raises (429 quota, 5xx, timeout, invalid JSON),
    the SAME request is retried on the fallback model. That is "model fallback" from Module 7.
    """
    primary = _gemini(LLM_MODEL, temperature).with_structured_output(schema)
    if LLM_FALLBACK_MODEL and LLM_FALLBACK_MODEL != LLM_MODEL:
        backup = _gemini(LLM_FALLBACK_MODEL, temperature).with_structured_output(schema)
        return primary.with_fallbacks([backup])
    return primary


@lru_cache
def embedder():
    """Local FastEmbed model: no API key, no cost, no rate limit for embeddings."""
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=EMBED_MODEL, cache_dir=str(ROOT / ".cache"))


def embed(texts: list[str]) -> list[list[float]]:
    return [v.tolist() for v in embedder().embed(texts)]
