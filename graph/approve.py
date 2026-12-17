"""Human-approved graph: only facts YOU mark correct are loaded. Precision of the loaded graph = 100% by construction.

    python -m graph.extract --only pm_kisan --limit 40     # LLM proposes facts (as before)
    python -m graph.approve export --n 50 --only pm_kisan  # appends unseen facts to data/graph/approval_review.csv
    (open the CSV: put 1 in `approve(1|0)` for facts the passage really states; you may also fix `scheme`/`object` text)
    python -m graph.approve report                         # how many approved, by document (a precision estimate)
    python -m graph.approve apply                          # writes data/graph/graph_approved.json
    python -m graph.approve load                           # upserts into Neo4j (never resets, never deletes)

Your earlier data/graph/precision_review.csv is never modified. Add --include-precision to apply to also use its `1` rows.
Rows you add by hand (chunk_id + scheme + relation + object + evidence + approve=1) work too.
"""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

from config import get_settings
from graph.grounding import verify_fact
from graph.load_neo4j import driver, load, stats
from graph.resolve import build_graph, graph_stats, load_aliases
from retrieval.store import load_chunks

COLS = ["fact_id", "chunk_id", "doc_id", "page", "language", "scheme", "relation", "object", "evidence", "passage",
        "approve(1|0)", "notes"]


def base() -> Path:
    return Path(get_settings().data_dir) / "graph"


def fact_id(chunk_id: str, scheme: str, relation: str, obj: str) -> str:
    return hashlib.md5(f"{chunk_id}|{scheme}|{relation}|{obj}".encode("utf-8")).hexdigest()[:10]


def latest_extractions() -> dict[str, dict]:
    p = base() / "extractions.jsonl"
    latest = {}
    for line in p.open(encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if not r.get("error"):
                latest[r["chunk_id"]] = r
    return latest


def read_rows(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open(encoding="utf-8"))) if path.exists() else []


def export(n: int, only: str = "", seed: int = 5) -> int:
    path = base() / "approval_review.csv"
    seen = {r["fact_id"] for r in read_rows(path)}
    chunks = load_chunks()
    pool = []
    for r in latest_extractions().values():
        if only and only not in r["doc_id"]:
            continue
        for f in r["facts"]:
            fid = fact_id(r["chunk_id"], f["scheme"], f["relation"], f["object"])
            if fid not in seen:
                pool.append((fid, r, f))
    random.Random(seed).shuffle(pool)
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(COLS)
        for fid, r, f in pool[:n]:
            w.writerow([fid, r["chunk_id"], r["doc_id"], r["page"], r["language"], f["scheme"], f["relation"],
                        f["object"], f["evidence"], chunks.get(r["chunk_id"], {}).get("text", "")[:1200], "", ""])
    print(f"added {min(n, len(pool))} facts to {path} ({len(pool)} unseen were available)")
    return min(n, len(pool))


def report() -> dict:
    rows = [r for r in read_rows(base() / "approval_review.csv") if r["approve(1|0)"].strip() in {"0", "1"}]
    out = {"reviewed": len(rows), "approved": sum(r["approve(1|0)"].strip() == "1" for r in rows)}
    out["approval_rate"] = round(out["approved"] / len(rows), 3) if rows else None
    by_doc: dict[str, list[int]] = {}
    for r in rows:
        by_doc.setdefault(r["doc_id"], []).append(r["approve(1|0)"].strip() == "1")
    out["by_doc"] = {d: f"{sum(v)}/{len(v)}" for d, v in by_doc.items()}
    return out


def approved_records(include_precision: bool = False) -> tuple[list[dict], int]:
    """Approved CSV rows -> extraction-style records (grouped per chunk). Returns (records, n_failing_grounding)."""
    chunks = load_chunks()
    meta = latest_extractions()
    schemes_path = base() / "doc_schemes.json"
    doc_schemes = json.loads(schemes_path.read_text(encoding="utf-8")) if schemes_path.exists() else {}
    rows = [r for r in read_rows(base() / "approval_review.csv") if r["approve(1|0)"].strip() == "1"]
    if include_precision:
        rows += [{**r, "approve(1|0)": "1", "doc_id": meta.get(r["chunk_id"], {}).get("doc_id", ""),
                  "page": meta.get(r["chunk_id"], {}).get("page", 0)}
                 for r in read_rows(base() / "precision_review.csv") if r["correct(1|0)"].strip() == "1"]
    recs: dict[str, dict] = {}
    failing = 0
    for r in rows:
        cid = r["chunk_id"]
        m = meta.get(cid, {})
        doc, page = r.get("doc_id") or m.get("doc_id"), r.get("page") or m.get("page")
        if not doc or cid not in chunks:
            print("skip (unknown chunk):", cid)
            continue
        f = {"scheme": r["scheme"].strip(), "relation": r["relation"].strip(), "object": r["object"].strip(),
             "evidence": r["evidence"].strip()}
        if not verify_fact(f, chunks[cid]["text"], doc_schemes.get(doc) or None)[0]:
            failing += 1  # human-edited text no longer matches the passage verbatim; kept because you approved it
        rec = recs.setdefault(cid, {"chunk_id": cid, "doc_id": doc, "page": int(page), "model": "human-approved",
                                    "extraction": chunks[cid]["extraction"], "language": chunks[cid]["language"], "facts": []})
        if f not in rec["facts"]:
            rec["facts"].append(f)
    return list(recs.values()), failing


def apply(include_precision: bool = False) -> dict:
    recs, failing = approved_records(include_precision)
    g = build_graph(recs, load_aliases())
    path = base() / "graph_approved.json"
    path.write_text(json.dumps(g, ensure_ascii=False, indent=1), encoding="utf-8")
    out = {"facts": sum(len(r["facts"]) for r in recs), "chunks": len(recs), "not_verbatim_after_edit": failing,
           **graph_stats(g), "file": str(path)}
    print(json.dumps(out, ensure_ascii=False))
    return out


def load_to_neo4j() -> None:
    g = json.loads((base() / "graph_approved.json").read_text(encoding="utf-8"))
    with driver() as d, d.session() as s:
        print(load(g, s, reset=False))  # MERGE only: nothing is ever deleted
        print(stats(s))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--n", type=int, default=50)
    e.add_argument("--only", default="")
    sub.add_parser("report")
    a = sub.add_parser("apply")
    a.add_argument("--include-precision", action="store_true")
    sub.add_parser("load")
    args = ap.parse_args()
    if args.cmd == "export":
        export(args.n, args.only)
    elif args.cmd == "report":
        print(json.dumps(report(), ensure_ascii=False, indent=1))
    elif args.cmd == "apply":
        apply(args.include_precision)
    else:
        load_to_neo4j()


if __name__ == "__main__":
    main()
