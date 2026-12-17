"""Retrieval pipeline with the four modes we will compare in Phase 7 (A, B here; C, D with the graph)."""
import threading
from dataclasses import dataclass, field

from config import get_settings
from retrieval.bm25 import BM25Index
from retrieval.hybrid import rrf_fuse
from retrieval.rerank import rerank
from retrieval.store import load_chunks
from retrieval.vector import vector_search

MODES = ("vector", "bm25", "hybrid", "hybrid_rerank", "graph", "hybrid_graph")
_lock = threading.Lock()
_state: dict = {}


@dataclass
class Hit:
    chunk: dict
    score: float
    ranks: dict = field(default_factory=dict)  # rank of this chunk in each retriever


def _load():
    with _lock:
        if "chunks" not in _state:
            chunks = load_chunks()
            _state["chunks"], _state["bm25"] = chunks, BM25Index(chunks)
        return _state["chunks"], _state["bm25"]


def reload() -> int:
    """Re-read chunks.jsonl and rebuild BM25 (call after ingestion / indexing)."""
    with _lock:
        _state.clear()
    return len(_load()[0])


def retrieve(query: str, mode: str = "hybrid_rerank", k: int | None = None) -> list[Hit]:
    s = get_settings()
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    k = k or s.top_k
    chunks, bm25 = _load()
    cand_k = max(s.candidate_k, k)
    if mode in ("graph", "hybrid_graph"):  # Phase 5: scheme-aware retrieval over the knowledge graph
        from retrieval.graph_retrieval import graph_retrieve

        return graph_retrieve(query, mode, k)

    if mode == "vector":
        return [Hit(chunks[i], sc, {"vector": r}) for r, (i, sc) in enumerate(vector_search(query, k), 1) if i in chunks]
    if mode == "bm25":
        return [Hit(chunks[i], sc, {"bm25": r}) for r, (i, sc) in enumerate(bm25.search(query, k), 1)]

    fused = rrf_fuse(
        {"vector": vector_search(query, cand_k), "bm25": bm25.search(query, cand_k)}, k=s.rrf_k
    )
    fused = [(i, sc, rk) for i, sc, rk in fused if i in chunks]
    if mode == "hybrid":
        return [Hit(chunks[i], sc, rk) for i, sc, rk in fused[:k]]

    cands = [chunks[i] for i, _, _ in fused[: max(s.rerank_candidates, k)]]
    rank_of = {i: rk for i, _, rk in fused}
    return [Hit(c, sc, rank_of[c["chunk_id"]]) for c, sc in rerank(query, cands, k)]
