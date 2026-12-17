"""Build / update the ChromaDB vector index from chunks.jsonl.

    python -m retrieval.index            # incremental: embeds only new or changed chunks
    python -m retrieval.index --rebuild  # drop the collection and re-embed everything
"""
import argparse
import hashlib
import logging

import chromadb

from config import get_settings
from retrieval.embed import embed_texts
from retrieval.store import load_chunks

log = logging.getLogger("retrieval.index")
BATCH = 64


_client = None


def _get_client():
    """One shared Chroma client (creating a PersistentClient per query is slow)."""
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=get_settings().chroma_dir)
    return _client


def get_collection(reset: bool = False):
    s = get_settings()
    client = _get_client()
    if reset:
        try:
            client.delete_collection(s.chroma_collection)
        except Exception:
            pass
    return client.get_or_create_collection(s.chroma_collection, metadata={"hnsw:space": "cosine"})


def index_text(c: dict) -> str:
    """What gets embedded: the document title gives the chunk context (e.g. which scheme)."""
    return f"{c.get('title', '')}\n{c['text']}".strip()


def _meta(c: dict, h: str) -> dict:
    m = {
        "doc_id": c["doc_id"], "title": c.get("title", ""), "page": int(c["page"]), "language": c["language"],
        "extraction": c["extraction"], "needs_review": bool(c.get("needs_review", False)), "h": h,
    }
    if c.get("ocr_conf") is not None:
        m["ocr_conf"] = float(c["ocr_conf"])
    return m


def build_index(rebuild: bool = False) -> dict:
    chunks = load_chunks()
    col = get_collection(reset=rebuild)
    existing = {}
    if col.count():
        got = col.get(include=["metadatas"])
        existing = {i: (m or {}).get("h") for i, m in zip(got["ids"], got["metadatas"])}

    hashes = {cid: hashlib.md5(index_text(c).encode("utf-8")).hexdigest() for cid, c in chunks.items()}
    stale = [i for i in existing if i not in chunks]
    todo = [cid for cid in chunks if existing.get(cid) != hashes[cid]]
    if stale:
        col.delete(ids=stale)

    for i in range(0, len(todo), BATCH):
        batch = todo[i : i + BATCH]
        emb = embed_texts([index_text(chunks[cid]) for cid in batch])
        col.upsert(
            ids=batch,
            embeddings=emb.tolist(),
            documents=[chunks[cid]["text"] for cid in batch],
            metadatas=[_meta(chunks[cid], hashes[cid]) for cid in batch],
        )
        log.info("indexed %d/%d", min(i + BATCH, len(todo)), len(todo))
    return {"total": col.count(), "embedded": len(todo), "removed": len(stale)}


if __name__ == "__main__":
    logging.basicConfig(level="INFO", format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    print(build_index(ap.parse_args().rebuild))
