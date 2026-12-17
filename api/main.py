import logging

import chromadb
import httpx
from fastapi import FastAPI
from neo4j import GraphDatabase

from config import get_settings
from api.rag import router as rag_router
from api.graph_routes import router as graph_router
from api.graphrag_routes import router as graphrag_router
from api.ui_routes import mount_ui, router as ui_router

settings = get_settings()
logging.basicConfig(level=settings.log_level)
log = logging.getLogger("kisansaathi")

app = FastAPI(title="KisanSaathi API", version="0.1.0")
app.include_router(rag_router)
app.include_router(graph_router)
app.include_router(graphrag_router)
app.include_router(ui_router)
mount_ui(app)  # serves frontend/dist at /app/ when built


def _warmup() -> None:
    """Load models + BM25 once so the first user request is not 30s slower than the rest."""
    import time

    t = time.time()
    try:
        from retrieval.embed import embed_query
        from retrieval.pipeline import _load
        from retrieval.rerank import rerank

        _load()
        embed_query("warmup")
        if settings.reranker_backend != "none":
            rerank("warmup", [{"text": "warmup"}], 1)
        log.info("warmup done in %.1fs", time.time() - t)
    except Exception as e:  # never block startup
        log.warning("warmup skipped: %s", e)


@app.on_event("startup")
def _startup() -> None:
    if settings.warmup_on_start and settings.embedding_backend != "hash":
        import threading

        threading.Thread(target=_warmup, daemon=True).start()


def check_neo4j() -> dict:
    try:
        driver = GraphDatabase.driver(
            settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password)
        )
        with driver.session() as session:
            session.run("RETURN 1").single()
        driver.close()
        return {"ok": True}
    except Exception as e:
        return {"ok": False, "error": str(e)[:200]}


def check_chroma() -> dict:
    try:
        client = chromadb.PersistentClient(path=settings.chroma_dir)
        col = client.get_or_create_collection(settings.chroma_collection)
        return {"ok": True, "chunks": col.count()}
    except Exception as e:
        return {"ok": False, "error": str(e)[:200]}


def check_ollama() -> dict:
    try:
        r = httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=3)
        r.raise_for_status()
        models = [m["name"] for m in r.json().get("models", [])]
        return {
            "ok": True,
            "answer_model": settings.answer_model,
            "model_available": settings.answer_model in models,
        }
    except Exception as e:
        return {"ok": False, "error": str(e)[:200]}


@app.get("/")
def root():
    return {"name": "KisanSaathi API", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    services = {
        "neo4j": check_neo4j(),
        "chroma": check_chroma(),
        "ollama": check_ollama(),
    }
    core_ok = services["neo4j"]["ok"] and services["chroma"]["ok"]
    return {
        "status": "ok" if core_ok else "degraded",
        "env": settings.app_env,
        "services": services,
    }
