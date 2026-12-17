"""Measure extraction precision by hand (the Phase 4 'done when').

    python -m graph.review export --n 100     # writes data/graph/precision_review.csv
    (open it, fill the `correct` column with 1 or 0 for each fact, judging against the passage text)
    python -m graph.review report             # precision with a 95% confidence interval, by relevance/language
Judge only against the passage shown (not the scan): the question is whether the fact is stated in the indexed text.
"""
import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

from config import get_settings
from retrieval.store import load_chunks


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - m) / d, (c + m) / d


def export(n: int, seed: int = 3) -> Path:
    base = Path(get_settings().data_dir) / "graph"
    recs = [json.loads(l) for l in (base / "extractions.jsonl").open(encoding="utf-8") if l.strip()]
    chunks = load_chunks()
    facts = [(r, f) for r in recs if not r.get("error") for f in r["facts"]]
    random.Random(seed).shuffle(facts)
    path = base / "precision_review.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["chunk_id", "language", "scheme", "relation", "object", "evidence", "passage", "correct(1|0)", "notes"])
        for r, f in facts[:n]:
            w.writerow([r["chunk_id"], r["language"], f["scheme"], f["relation"], f["object"], f["evidence"],
                        chunks.get(r["chunk_id"], {}).get("text", "")[:1200], "", ""])
    print(f"wrote {min(n, len(facts))} facts to {path}")
    return path


def report(path: Path | None = None) -> dict:
    path = path or Path(get_settings().data_dir) / "graph" / "precision_review.csv"
    rows = [r for r in csv.DictReader(path.open(encoding="utf-8")) if r["correct(1|0)"].strip() in {"0", "1"}]
    out = {}
    groups = {"all": rows}
    for key in ("language", "relation"):
        for r in rows:
            groups.setdefault(f"{key}={r[key]}", []).append(r)
    for name, rs in groups.items():
        k = sum(r["correct(1|0)"].strip() == "1" for r in rs)
        lo, hi = wilson(k, len(rs))
        out[name] = {"n": len(rs), "precision": round(k / len(rs), 3), "ci95": [round(lo, 3), round(hi, 3)]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--n", type=int, default=100)
    sub.add_parser("report")
    a = ap.parse_args()
    if a.cmd == "export":
        export(a.n)
    else:
        for k, v in report().items():
            print(f"{k:28s} n={v['n']:3d} precision={v['precision']:.2f}  95% CI {v['ci95']}")


if __name__ == "__main__":
    main()
