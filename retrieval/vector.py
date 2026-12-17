from retrieval.embed import embed_query
from retrieval.index import get_collection


def vector_search(query: str, k: int = 30) -> list[tuple[str, float]]:
    col = get_collection()
    if col.count() == 0:
        return []
    r = col.query(query_embeddings=[embed_query(query)], n_results=min(k, col.count()), include=["distances"])
    return [(i, 1.0 - d) for i, d in zip(r["ids"][0], r["distances"][0])]  # cosine similarity
