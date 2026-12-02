"""Steps 2-4 of RAG: EMBED + STORE (Qdrant) and RETRIEVE (hybrid search with fusion).

Retrieval-quality techniques used (all from Modules 2-3):
  1. Metadata filtering   -> search ONLY the candidate being screened (run_id + candidate_id filter),
                             so evidence can never leak from another person's resume.
  2. Query expansion      -> each skill is searched with its synonyms too ("K8s", "EKS" for Kubernetes),
                             which the JD analyst generated.
  3. Hybrid search        -> dense vectors catch meaning ("built agent workflows" ~ "LangGraph"),
                             BM25 catches exact keywords/acronyms dense models blur ("C#", "gRPC").
  4. Reciprocal Rank Fusion (RRF) -> merges all those ranked lists without tuning score scales:
                             score(doc) = sum over lists of 1 / (60 + rank).
  5. Evidence weighting   -> a bullet in Experience/Projects ("built X with Qdrant") is stronger proof
                             than a bare keyword in a Skills list, so those sections get a small boost.
"""
from __future__ import annotations

import re
import uuid
from functools import lru_cache

from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

from ..config import COLLECTION, QDRANT_URL, RUNTIME, embed
from ..observability import log
from .parsing import chunk_resume

RRF_K = 60
SECTION_WEIGHT = {"Experience": 1.3, "Employment": 1.3, "Work History": 1.3, "Projects": 1.2,
                  "Open Source": 1.2, "Skills": 0.8, "Technical Skills": 0.8, "Header": 0.6}
_TOKEN = re.compile(r"[a-z0-9+#.]+")


@lru_cache
def client() -> QdrantClient:
    """Qdrant server in Docker; if it is down, fall back to embedded on-disk Qdrant (still persistent)."""
    try:
        c = QdrantClient(url=QDRANT_URL, timeout=5)
        c.get_collections()
        log.info("Qdrant server at %s", QDRANT_URL)
        return QdrantClient(url=QDRANT_URL, timeout=60)
    except Exception:
        log.warning("Qdrant server unreachable; using embedded Qdrant in data/runtime/qdrant")
        return QdrantClient(path=str(RUNTIME / "qdrant"))


def ensure_collection(dim: int = 384) -> None:
    c = client()
    if not c.collection_exists(COLLECTION):
        c.create_collection(COLLECTION, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))
        # payload indexes make filtered search fast as the collection grows
        for field in ("run_id", "candidate_id"):
            c.create_payload_index(COLLECTION, field, models.PayloadSchemaType.KEYWORD)


def index_resume(run_id: str, resume: dict) -> int:
    """Chunk + embed + upsert one resume. Deterministic point IDs make re-indexing idempotent
    (running ingestion twice after a crash overwrites instead of duplicating)."""
    ensure_collection()
    chunks = chunk_resume(resume)
    vectors = embed([ch["text"] for ch in chunks])
    points = [
        models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{run_id}/{ch['chunk_id']}")),
                           vector=vec, payload={**ch, "run_id": run_id})
        for ch, vec in zip(chunks, vectors)
    ]
    client().upsert(COLLECTION, points=points, wait=True)
    return len(points)


def _filter(run_id: str, candidate_id: str) -> models.Filter:
    return models.Filter(must=[
        models.FieldCondition(key="run_id", match=models.MatchValue(value=run_id)),
        models.FieldCondition(key="candidate_id", match=models.MatchValue(value=candidate_id)),
    ])


def candidate_chunks(run_id: str, candidate_id: str) -> list[dict]:
    points, _ = client().scroll(COLLECTION, scroll_filter=_filter(run_id, candidate_id), limit=500)
    return [p.payload for p in points]


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def hybrid_search(run_id: str, candidate_id: str, queries: list[str], k: int = 3) -> list[dict]:
    """Search one candidate's resume with several query phrasings, dense + BM25, fused with RRF."""
    chunks = candidate_chunks(run_id, candidate_id)
    if not chunks:
        return []
    by_id = {ch["chunk_id"]: ch for ch in chunks}
    bm25 = BM25Okapi([_tokens(ch["text"]) for ch in chunks])
    fused: dict[str, float] = {}

    query_vectors = embed(queries)
    for q, qvec in zip(queries, query_vectors):
        # dense ranking
        hits = client().query_points(COLLECTION, query=qvec, query_filter=_filter(run_id, candidate_id),
                                     limit=k * 2).points
        for rank, h in enumerate(hits):
            fused[h.payload["chunk_id"]] = fused.get(h.payload["chunk_id"], 0) + 1 / (RRF_K + rank + 1)
        # sparse (keyword) ranking; skip chunks with zero keyword overlap
        scores = bm25.get_scores(_tokens(q))
        ranked = sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: -scores[i])[: k * 2]
        for rank, i in enumerate(ranked):
            cid = chunks[i]["chunk_id"]
            fused[cid] = fused.get(cid, 0) + 1 / (RRF_K + rank + 1)

    for cid in fused:
        fused[cid] *= SECTION_WEIGHT.get(by_id[cid]["section"], 1.0)
    best = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
    return [{**by_id[cid], "score": round(score, 4)} for cid, score in best]
