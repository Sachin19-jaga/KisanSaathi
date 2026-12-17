def rrf_fuse(rankings: dict[str, list[tuple[str, float]]], k: int = 60,
             weights: dict[str, float] | None = None) -> list[tuple[str, float, dict]]:
    """Reciprocal Rank Fusion. rankings = {"vector": [(id, score), ...], "bm25": [...]} (best first).
    Returns [(id, fused_score, {source: rank})] best first."""
    weights = weights or {}
    fused: dict[str, float] = {}
    ranks: dict[str, dict] = {}
    for name, lst in rankings.items():
        for rank, (cid, _) in enumerate(lst, start=1):
            fused[cid] = fused.get(cid, 0.0) + weights.get(name, 1.0) / (k + rank)
            ranks.setdefault(cid, {})[name] = rank
    return [(cid, s, ranks[cid]) for cid, s in sorted(fused.items(), key=lambda x: -x[1])]
