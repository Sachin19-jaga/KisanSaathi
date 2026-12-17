"""Turn verified facts into a clean graph (nodes + edges) with provenance.

    python -m graph.resolve                    # data/graph/extractions.jsonl -> data/graph/graph.json
    python -m graph.resolve --suggest-merges   # also write cross-language alias suggestions (bge-m3, local)

Entity resolution is deliberately conservative: exact alias match (graph/aliases.json, extend it with your
schemes), then fuzzy match within the same label. English <-> Tamil scheme names are NOT merged automatically;
likely pairs are written to graph_merge_candidates.csv for you to approve by adding them to aliases.json.
"""
import argparse
import csv
import hashlib
import json
import logging
import re
from pathlib import Path

from rapidfuzz import fuzz, process

from config import get_settings
from graph.grounding import norm
from graph.schema import RELATIONS

log = logging.getLogger("graph.resolve")
FUZZY = 90
_AMOUNT = re.compile(r"(?:rs\.?|₹|ரூ\.?)\s*(\d+(?:,\d+)*(?:\.\d+)?)\s*(lakh|crore|லட்சம்|கோடி)?", re.I)
_MULT = {"lakh": 1e5, "லட்சம்": 1e5, "crore": 1e7, "கோடி": 1e7}


def is_tamil(t: str) -> bool:
    letters = [c for c in t if c.isalpha()]
    return bool(letters) and sum("\u0b80" <= c <= "\u0bff" for c in letters) / len(letters) > 0.5


def parse_amounts(text: str) -> list[float]:
    out = []
    for num, unit in _AMOUNT.findall(norm(text).replace("rs ", "rs.")):
        out.append(float(num.replace(",", "")) * _MULT.get(unit.lower(), 1))
    return out


def load_aliases(path: Path | None = None) -> dict[str, str]:
    """normalized alias -> canonical scheme id"""
    path = path or Path(__file__).with_name("aliases.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return {norm(a): cid for cid, names in data.items() for a in names + [cid.replace("_", " ")]}


def _hid(label: str, name: str) -> str:
    return f"{label[:3].lower()}_{hashlib.md5(norm(name).encode('utf-8')).hexdigest()[:10]}"


class Resolver:
    def __init__(self, aliases: dict[str, str]):
        self.aliases = aliases
        self.nodes: dict[str, dict] = {}
        self.by_label: dict[str, dict[str, str]] = {}  # label -> normalized name -> node id

    def _add_node(self, nid: str, label: str, name: str) -> dict:
        n = self.nodes.setdefault(nid, {"id": nid, "label": label, "name": name, "name_en": None, "name_ta": None,
                                        "aliases": []})
        key = "name_ta" if is_tamil(name) else "name_en"
        n[key] = n[key] or name
        if name not in n["aliases"]:
            n["aliases"].append(name)
        self.by_label.setdefault(label, {})[norm(name)] = nid
        return n

    def resolve(self, label: str, name: str) -> str:
        key = norm(name)
        if label == "Scheme" and key in self.aliases:
            nid = self.aliases[key]
            self._add_node(nid, label, name)
            return nid
        known = self.by_label.get(label, {})
        if key in known:
            return known[key]
        if known:
            hit = process.extractOne(key, list(known), scorer=fuzz.token_set_ratio, score_cutoff=FUZZY)
            if hit and is_tamil(name) == is_tamil(self.nodes[known[hit[0]]]["name"]):
                self._add_node(known[hit[0]], label, name)
                return known[hit[0]]
        nid = _hid(label, name)
        self._add_node(nid, label, name)
        return nid


def build_graph(extractions: list[dict], aliases: dict[str, str]) -> dict:
    r = Resolver(aliases)
    edges: dict[tuple, dict] = {}
    chunks: dict[str, dict] = {}
    for rec in extractions:
        cid = rec["chunk_id"]
        chunks[cid] = {"id": cid, "label": "Chunk", "doc_id": rec["doc_id"], "page": rec["page"]}
        for f in rec["facts"]:
            sid = r.resolve("Scheme", f["scheme"])
            label = RELATIONS[f["relation"]]
            oid = r.resolve(label, f["object"])
            if label == "Benefit":
                amounts = parse_amounts(f["object"])
                if amounts:
                    r.nodes[oid]["amounts"] = sorted(set(r.nodes[oid].get("amounts", []) + amounts))
            prov = {"doc_id": rec["doc_id"], "page": rec["page"], "chunk_id": cid, "evidence": f["evidence"],
                    "model": rec["model"], "extraction": rec["extraction"]}
            e = edges.setdefault((sid, f["relation"], oid), {"src": sid, "rel": f["relation"], "dst": oid,
                                                             "src_label": "Scheme", "dst_label": label, "prov": []})
            if all(p["chunk_id"] != cid for p in e["prov"]):
                e["prov"].append(prov)
            for a, rel, alabel in ((sid, "MENTIONED_IN", "Scheme"), (oid, "EVIDENCED_BY", label)):
                edges.setdefault((a, rel, cid), {"src": a, "rel": rel, "dst": cid, "src_label": alabel,
                                                 "dst_label": "Chunk", "prov": []})
    used = {e["dst"] for e in edges.values() if e["dst_label"] == "Chunk"}
    nodes = list(r.nodes.values()) + [c for cid, c in chunks.items() if cid in used]
    return {"nodes": nodes, "edges": list(edges.values())}


def graph_stats(g: dict) -> dict:
    labels, rels = {}, {}
    for n in g["nodes"]:
        labels[n["label"]] = labels.get(n["label"], 0) + 1
    for e in g["edges"]:
        rels[e["rel"]] = rels.get(e["rel"], 0) + 1
    return {"nodes": labels, "edges": rels}


def suggest_merges(g: dict, path: Path, threshold: float = 0.75) -> int:
    """English <-> Tamil scheme-name pairs that look like the same scheme (bge-m3, local). Human approval needed."""
    from retrieval.embed import embed_texts

    schemes = [n for n in g["nodes"] if n["label"] == "Scheme"]
    en = [(n["id"], a) for n in schemes for a in n["aliases"] if not is_tamil(a)]
    ta = [(n["id"], a) for n in schemes for a in n["aliases"] if is_tamil(a)]
    rows = []
    if en and ta:
        sim = embed_texts([a for _, a in en]) @ embed_texts([a for _, a in ta]).T
        for i, (eid, ea) in enumerate(en):
            for j, (tid, ta_name) in enumerate(ta):
                if eid != tid and sim[i, j] >= threshold:
                    rows.append({"english": ea, "tamil": ta_name, "similarity": round(float(sim[i, j]), 3),
                                 "add_to_aliases_json": f'"{eid}": [..., "{ta_name}"]'})
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["english", "tamil", "similarity", "add_to_aliases_json"])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: -r["similarity"]))
    return len(rows)


def main() -> None:
    logging.basicConfig(level="INFO", format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--suggest-merges", action="store_true")
    a = ap.parse_args()
    base = Path(get_settings().data_dir) / "graph"
    recs = [json.loads(l) for l in (base / "extractions.jsonl").open(encoding="utf-8") if l.strip()]
    latest = {}
    for r in recs:  # newest successful extraction per chunk wins
        if not r.get("error"):
            latest[r["chunk_id"]] = r
    g = build_graph(list(latest.values()), load_aliases())
    (base / "graph.json").write_text(json.dumps(g, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(graph_stats(g), ensure_ascii=False))
    if a.suggest_merges:
        print("merge candidates:", suggest_merges(g, base / "graph_merge_candidates.csv"))


if __name__ == "__main__":
    main()
