"""Idempotent Phase 4 patch: Makefile targets + graph API routes in api/main.py.
    python scripts/apply_phase4_patch.py && docker compose restart api"""
import re
from pathlib import Path

todo = []


def rw(path, fn):
    p = Path(path)
    if not p.exists():
        todo.append(f"{path} not found")
        return
    old = p.read_text(encoding="utf-8")
    new = fn(old)
    print(("patched  " if new != old else "ok       ") + path)
    if new != old:
        p.write_text(new, encoding="utf-8")


def patch_main(t):
    if "graph_routes" in t:
        return t
    t2 = re.sub(r"(from api\.rag import router as rag_router\n)", r"\1from api.graph_routes import router as graph_router\n", t, count=1)
    t2 = re.sub(r"(app\.include_router\(rag_router\)\n)", r"\1app.include_router(graph_router)\n", t2, count=1)
    if "graph_router" not in t2 or t2.count("graph_router") < 2:
        todo.append("api/main.py: add `from api.graph_routes import router as graph_router` and `app.include_router(graph_router)`")
        return t
    return t2


MAKE = (
    "\n# ---- Phase 4: knowledge graph (all local) ----\n"
    "g-extract-sample:\n\tdocker compose exec api python -m graph.extract --limit 20\n\n"
    "g-extract:\n\tdocker compose exec api python -m graph.extract\n\n"
    "g-extract-7b:\n\tdocker compose exec api python -m graph.extract --model qwen2.5:7b\n\n"
    "g-resolve:\n\tdocker compose exec api python -m graph.resolve --suggest-merges\n\n"
    "g-load:\n\tdocker compose exec api python -m graph.load_neo4j\n\n"
    "g-stats:\n\tdocker compose exec api python -m graph.load_neo4j --stats\n\n"
    "g-review-export:\n\tdocker compose exec api python -m graph.review export --n 100\n\n"
    "g-review-report:\n\tdocker compose exec api python -m graph.review report\n\n"
    "test-graph:\n\tdocker compose exec -e EMBEDDING_BACKEND=hash -e RERANKER_BACKEND=none api pytest -q eval/test_graph.py\n"
)
rw("api/main.py", patch_main)
rw("Makefile", lambda t: t if "graph.extract" in t else t.rstrip("\n") + "\n" + MAKE)
print("\nManual steps needed:\n - " + "\n - ".join(todo) if todo else "\nAll patches applied.")

