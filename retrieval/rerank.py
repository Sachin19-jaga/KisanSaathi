"""Cross-encoder reranker (BAAI/bge-reranker-v2-m3). Scores are 0..1 relevance probabilities."""
import threading

from config import get_settings

_lock = threading.Lock()
_model = None


def _get_model():
    global _model
    with _lock:
        if _model is None:
            from sentence_transformers import CrossEncoder

            _model = CrossEncoder(get_settings().reranker_model, max_length=512)
        return _model


def rerank(query: str, candidates: list[dict], top_k: int) -> list[tuple[dict, float]]:
    """candidates = chunk dicts. Returns [(chunk, score)] best first. Backend 'none' keeps the input order."""
    if not candidates:
        return []
    if get_settings().reranker_backend == "none":
        return [(c, 0.0) for c in candidates[:top_k]]
    pairs = [(query, c["text"][: get_settings().rerank_chars]) for c in candidates]
    scores = _get_model().predict(pairs, batch_size=8)
    ranked = sorted(zip(candidates, (float(s) for s in scores)), key=lambda x: -x[1])
    return ranked[:top_k]
