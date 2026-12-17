import threading
from collections import OrderedDict
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from config import get_settings
from generation.answer import LLMUnavailable, answer_question
from retrieval.pipeline import MODES, reload, retrieve

router = APIRouter(tags=["rag"])


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    mode: Literal["vector", "bm25", "hybrid", "hybrid_rerank", "graph", "hybrid_graph"] = "hybrid_rerank"
    k: int = Field(5, ge=1, le=10)


_cache: OrderedDict = OrderedDict()  # identical repeated questions are served from memory
_cache_lock = threading.Lock()


@router.post("/ask")
def ask(req: AskRequest):
    size = get_settings().query_cache_size
    key = (req.question.strip().lower(), req.mode, req.k)
    if size > 0:
        with _cache_lock:
            if key in _cache:
                _cache.move_to_end(key)
                return {**_cache[key], "cached": True}
    try:
        result = answer_question(req.question, req.mode, req.k)
        if size > 0:
            with _cache_lock:
                _cache[key] = result
                while len(_cache) > size:
                    _cache.popitem(last=False)
        return result
    except FileNotFoundError as e:
        raise HTTPException(409, str(e))
    except LLMUnavailable as e:
        raise HTTPException(503, str(e))


@router.get("/search")
def search(q: str = Query(min_length=2), mode: str = "hybrid_rerank", k: int = Query(5, ge=1, le=20)):
    """Retrieval only (no LLM): useful to inspect what the retriever returns."""
    if mode not in MODES:
        raise HTTPException(422, f"mode must be one of {MODES}")
    try:
        hits = retrieve(q, mode, k)
    except FileNotFoundError as e:
        raise HTTPException(409, str(e))
    return [
        {"rank": i, "score": round(h.score, 4), "ranks": h.ranks, "chunk_id": h.chunk["chunk_id"],
         "title": h.chunk["title"], "page": h.chunk["page"], "language": h.chunk["language"],
         "extraction": h.chunk["extraction"], "needs_review": h.chunk.get("needs_review", False),
         "text": h.chunk["text"]}
        for i, h in enumerate(hits, 1)
    ]


@router.post("/admin/reindex")
def reindex():
    """Embed new/changed chunks and reload BM25. Local use only (no auth yet)."""
    from retrieval.index import build_index

    stats = build_index()
    with _cache_lock:
        _cache.clear()
    return {**stats, "bm25_chunks": reload()}
