"""Read-side access to the knowledge graph for retrieval.
Backends: Neo4j (live, via the same driver as the loader) or the graph JSON file (no Neo4j needed).
GRAPH_BACKEND = auto (default: Neo4j if it has schemes, else JSON) | neo4j | json | off
GRAPH_FILE    = path of a graph json (default: data/graph/graph_approved.json, else graph.json)"""
import json
import os
import threading
import time
from pathlib import Path

from config import get_settings

_REL = ["OFFERS", "REQUIRES_ELIGIBILITY", "REQUIRES_DOC", "ADMINISTERED_BY", "TARGETS"]
_lock = threading.Lock()
_cache: dict = {}


class JsonStore:
    name = "json"

    def __init__(self, graph: dict):
        nodes = {n["id"]: n for n in graph["nodes"]}
        self._schemes = {n["id"]: list(n.get("aliases", [])) for n in graph["nodes"] if n["label"] == "Scheme"}
        self._facts: dict[str, list[dict]] = {}
        for e in graph["edges"]:
            if e["rel"] in _REL and e["src"] in self._schemes:
                for p in e.get("prov", []):
                    self._facts.setdefault(e["src"], []).append(
                        {"scheme": e["src"], "rel": e["rel"], "object": nodes.get(e["dst"], {}).get("name", ""),
                         "evidence": p["evidence"], "doc_id": p["doc_id"], "page": p["page"], "chunk_id": p["chunk_id"]})

    def schemes(self) -> dict[str, list[str]]:
        return self._schemes

    def facts(self, scheme_ids: list[str]) -> list[dict]:
        return [f for sid in scheme_ids for f in self._facts.get(sid, [])]


class Neo4jStore:
    name = "neo4j"

    def __init__(self, drv):
        self.drv = drv

    def schemes(self) -> dict[str, list[str]]:
        with self.drv.session() as s:
            return {r["id"]: r["aliases"] or [] for r in (x.data() for x in s.run(
                "MATCH (s:Scheme) RETURN s.id AS id, s.aliases AS aliases"))}

    def facts(self, scheme_ids: list[str]) -> list[dict]:
        q = ("MATCH (s:Scheme)-[e]->(o) WHERE s.id IN $ids AND type(e) IN $rels "
             "RETURN s.id AS scheme, type(e) AS rel, o.name AS object, e.prov AS prov")
        out = []
        with self.drv.session() as s:
            for row in (x.data() for x in s.run(q, ids=scheme_ids, rels=_REL)):
                for p in json.loads(row["prov"] or "[]"):
                    out.append({"scheme": row["scheme"], "rel": row["rel"], "object": row["object"],
                                "evidence": p["evidence"], "doc_id": p["doc_id"], "page": p["page"], "chunk_id": p["chunk_id"]})
        return out


def _json_path() -> Path | None:
    """Return only an explicitly approved graph JSON file."""
    env = os.environ.get("GRAPH_FILE")
    base = Path(get_settings().data_dir) / "graph"
    candidates = ([Path(env)] if env else []) + [base / "graph_approved.json"]
    for p in candidates:
        if p.name == "graph_approved.json" and p.is_file():
            return p
    return None

def _build():
    mode = os.environ.get("GRAPH_BACKEND", "auto").lower()
    if mode == "off":
        return None
    if mode in ("auto", "neo4j"):
        try:
            from neo4j import GraphDatabase

            c = get_settings()
            d = GraphDatabase.driver(c.neo4j_uri, auth=(c.neo4j_user, c.neo4j_password),
                                     connection_timeout=3, connection_acquisition_timeout=3)
            store = Neo4jStore(d)
            if store.schemes() or mode == "neo4j":
                return store
        except Exception:  # noqa: BLE001  Neo4j down: fall through to the JSON file
            if mode == "neo4j":
                return None
    p = _json_path()
    return JsonStore(json.loads(p.read_text(encoding="utf-8"))) if p else None


def get_store(ttl: int = 60):
    """Cached for `ttl` seconds so a graph reload is picked up without restarting the API."""
    with _lock:
        hit = _cache.get("store")
        if hit and time.time() - hit[0] < ttl:
            return hit[1]
        store = _build()
        _cache["store"] = (time.time(), store)
        return store


def reset_cache() -> None:
    with _lock:
        _cache.clear()

