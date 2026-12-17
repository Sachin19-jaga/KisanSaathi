from fastapi import APIRouter, Query

from retrieval.graph_retrieval import detect_relations, link_schemes
from retrieval.graph_store import get_store

router = APIRouter(prefix="/graph", tags=["graph"])


@router.get("/link")
def link(q: str = Query(min_length=2)):
    """Which schemes the graph recognises in a question, and what it knows about them (for a 'why this answer' panel)."""
    store = get_store()
    if store is None:
        return {"backend": None, "schemes": [], "facts": [], "relations_asked": []}
    ids = link_schemes(q, store)
    return {"backend": store.name, "schemes": ids, "relations_asked": sorted(detect_relations(q)),
            "facts": [{k: f[k] for k in ("scheme", "rel", "object", "evidence", "doc_id", "page")} for f in store.facts(ids)]}
