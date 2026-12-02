"""Helpers every agent shares."""
from __future__ import annotations

import time
from typing import Callable, TypeVar

from ..observability import log

T = TypeVar("T")


def agent_config(agent: str) -> dict:
    """Tag each LLM call with the agent's name -> token tracking and Langfuse group calls per agent."""
    return {"metadata": {"agent": agent}, "run_name": agent, "tags": [agent]}


def with_retries(fn: Callable[[], T], *, what: str, attempts: int = 3, base_delay: float = 2.0) -> T:
    """Retry with exponential backoff (2s, 4s, ...). Used around whole agent steps.

    Layers of failure handling in HireLens, from inner to outer:
      1. the Gemini SDK retries a single HTTP call (max_retries=3)
      2. with_fallbacks() switches to the backup model if the main one keeps failing
      3. THIS helper retries the whole agent step (e.g. a bad JSON answer, a flaky tool)
      4. if it still fails, the node records a 'failed' result instead of crashing the run
      5. and because every step is checkpointed in Postgres, a crashed run can be resumed
    """
    last: Exception | None = None
    for i in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:          # noqa: BLE001 - we re-raise after the last attempt
            last = exc
            log.warning("%s failed (attempt %d/%d): %s", what, i, attempts, str(exc)[:200])
            if i < attempts:
                time.sleep(base_delay * 2 ** (i - 1))
    assert last is not None
    raise last
