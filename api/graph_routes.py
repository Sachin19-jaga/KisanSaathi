from fastapi import APIRouter, HTTPException, Query

from graph.load_neo4j import driver, stats

router = APIRouter(prefix="/graph", tags=["graph"])


@router.get("/stats")
def graph_stats():
    try:
        with driver() as d, d.session() as s:
            return stats(s)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(503, f"Neo4j unavailable: {e}")


@router.get("/scheme")
def scheme(name: str = Query(min_length=2)):
    """A scheme with everything the graph knows about it, each fact with its evidence quote and page."""
    q = ("MATCH (s:Scheme) WHERE any(a IN s.aliases WHERE toLower(a) CONTAINS toLower($n)) OR s.id = $n "
         "OPTIONAL MATCH (s)-[e]->(o) WHERE type(e) IN ['OFFERS','REQUIRES_ELIGIBILITY','REQUIRES_DOC','ADMINISTERED_BY','TARGETS'] "
         "RETURN s.id AS id, s.aliases AS aliases, type(e) AS rel, o.name AS object, o.amounts AS amounts, "
         "e.evidence AS evidence, e.pages AS pages, e.doc_ids AS docs ORDER BY rel")
    try:
        with driver() as d, d.session() as s:
            rows = [r.data() for r in s.run(q, n=name)]
    except Exception as e:  # noqa: BLE001
        raise HTTPException(503, f"Neo4j unavailable: {e}")
    if not rows:
        raise HTTPException(404, f"No scheme matching {name!r}")
    schemes: dict = {}
    for r in rows:
        sc = schemes.setdefault(r["id"], {"id": r["id"], "aliases": r["aliases"], "facts": []})
        if r["rel"]:
            sc["facts"].append({k: r[k] for k in ("rel", "object", "amounts", "evidence", "pages", "docs")})
    return list(schemes.values())
