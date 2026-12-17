"""Load data/graph/graph.json into Neo4j (idempotent MERGE; safe to re-run).

    python -m graph.load_neo4j            # upsert
    python -m graph.load_neo4j --reset    # delete OUR nodes first (labels in graph/schema.py), then load
    python -m graph.load_neo4j --stats
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from neo4j import GraphDatabase

from config import get_settings
from graph.schema import LABELS


def node_props(n: dict) -> dict:
    skip = {"id", "label", "aliases"}
    p = {k: v for k, v in n.items() if k not in skip and v is not None}
    p["aliases"] = n.get("aliases", [])
    return p


def edge_props(e: dict) -> dict:
    prov = e.get("prov", [])
    p = {"count": len(prov)}
    if prov:
        p.update({"doc_ids": sorted({x["doc_id"] for x in prov}), "pages": sorted({int(x["page"]) for x in prov}),
                  "chunk_ids": [x["chunk_id"] for x in prov], "evidence": prov[0]["evidence"],
                  "extraction": prov[0]["extraction"], "model": prov[0]["model"],
                  "prov": json.dumps(prov, ensure_ascii=False)})  # Neo4j properties cannot hold maps
    return p


def load(graph: dict, session, reset: bool = False) -> dict:
    if reset:
        session.run("MATCH (n) WHERE any(l IN labels(n) WHERE l IN $labels) DETACH DELETE n", labels=LABELS)
    for label in LABELS:
        session.run(f"CREATE CONSTRAINT {label.lower()}_id IF NOT EXISTS FOR (n:{label}) REQUIRE n.id IS UNIQUE")

    by_label = defaultdict(list)
    for n in graph["nodes"]:
        by_label[n["label"]].append({"id": n["id"], "props": node_props(n)})
    for label, rows in by_label.items():
        session.run(f"UNWIND $rows AS r MERGE (n:{label} {{id: r.id}}) SET n += r.props", rows=rows)

    by_rel = defaultdict(list)
    for e in graph["edges"]:
        by_rel[(e["rel"], e["src_label"], e["dst_label"])].append({"src": e["src"], "dst": e["dst"], "props": edge_props(e)})
    for (rel, sl, dl), rows in by_rel.items():
        session.run(f"UNWIND $rows AS r MATCH (a:{sl} {{id: r.src}}) MATCH (b:{dl} {{id: r.dst}}) "
                    f"MERGE (a)-[e:{rel}]->(b) SET e += r.props", rows=rows)
    return {"nodes": {k: len(v) for k, v in by_label.items()}, "edges": {f"{k[0]}": len(v) for k, v in by_rel.items()}}


def stats(session) -> dict:
    nodes = {r["l"]: r["c"] for r in session.run("MATCH (n) UNWIND labels(n) AS l RETURN l, count(*) AS c ORDER BY c DESC")}
    rels = {r["t"]: r["c"] for r in session.run("MATCH ()-[e]->() RETURN type(e) AS t, count(*) AS c ORDER BY c DESC")}
    return {"nodes": nodes, "relationships": rels}


def driver():
    s = get_settings()
    return GraphDatabase.driver(s.neo4j_uri, auth=(s.neo4j_user, s.neo4j_password))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--stats", action="store_true")
    a = ap.parse_args()
    with driver() as d, d.session() as s:
        if not a.stats:
            path = Path(get_settings().data_dir) / "graph" / "graph.json"
            print(load(json.loads(path.read_text(encoding="utf-8")), s, a.reset))
        print(stats(s))


if __name__ == "__main__":
    main()
