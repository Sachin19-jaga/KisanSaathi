"""Graph-augmented retrieval (Phase 5). Two modes:

  graph         graph only: passages that are evidence for the linked scheme's facts (honest "C" baseline;
                returns nothing when no scheme is recognised).
  hybrid_graph  hybrid + rerank, but scheme-scoped: when the question names a scheme the graph knows, only passages from
                that scheme's documents compete, graph-evidence passages are added to the pool and get a small bonus,
                and the relation the question asks about (documents / eligibility / amount ...) is preferred.
                Falls back to plain hybrid_rerank whenever the graph cannot help (no scheme, no facts, scope too narrow).

Every hit carries ranks["route"] and ranks["schemes"] so you can see why it was chosen."""
import re

from rapidfuzz import fuzz

from config import get_settings
from retrieval.graph_store import get_store
from retrieval.rerank import rerank
from retrieval.tokenize import tokenize

INTENT = {
    "REQUIRES_DOC": r"document|certificate|proof|papers?\b|ஆவண|சான்றிதழ்",
    "REQUIRES_ELIGIBILITY": r"eligib|who can|qualif|entitled|தகுதி|யார் யார்",
    "OFFERS": r"how much|amount|subsid|benefit|assistance|instal|income support|எவ்வளவு|தொகை|மானிய|உதவி|தவணை",
    "ADMINISTERED_BY": r"department|who (runs|manages|implements)|office|துறை|அலுவலகம்",
    "TARGETS": r"who (is|are|gets)|which farmers|beneficiar|small farmers|பயனாளி|யாருக்கு",
}


def _lnorm(t: str) -> str:
    t = re.sub(r"[-_./]", " ", t.lower())
    return " ".join(t.split())


def _fuzzy_words(alias: str, q: str, cutoff: int = 88) -> bool:
    """Typo-tolerant match on whole-word windows (so 'pmkisan' does not match inside 'pmkisanxyz')."""
    words, n = q.split(), len(alias.split())
    return any(fuzz.ratio(alias, " ".join(words[i:i + n])) >= cutoff for i in range(len(words) - n + 1))


def link_schemes(query: str, store) -> list[str]:
    """Schemes named in the question: alias match on word boundaries (Latin) or substring (Tamil, inflected), plus fuzzy."""
    q = _lnorm(query)
    found = []
    for sid, aliases in store.schemes().items():
        for a in aliases + [sid.replace("_", " ")]:
            na = _lnorm(a)
            if len(na) < 4:
                continue
            if na.isascii():
                hit = re.search(rf"(?<!\w){re.escape(na)}(?!\w)", q) or (len(na) >= 7 and _fuzzy_words(na, q))
            else:
                hit = na in q or (len(na) >= 6 and fuzz.partial_ratio(na, q) >= 92)
            if hit:
                found.append(sid)
                break
    return found


def detect_relations(query: str) -> set[str]:
    q = query.lower()
    return {rel for rel, pat in INTENT.items() if re.search(pat, q)}


def _lex(query: str, text: str) -> float:
    qt = set(tokenize(query))
    return len(qt & set(tokenize(text))) / len(qt) if qt else 0.0


def _tag(hits: list, route: str, schemes: list[str]) -> list:
    for h in hits:
        h.ranks = {**h.ranks, "route": route, "schemes": schemes}
    return hits


def graph_retrieve(query: str, mode: str, k: int | None = None) -> list:
    from retrieval import pipeline as P  # lazy: pipeline imports this module lazily too

    s = get_settings()
    k = k or s.top_k
    store = get_store()
    linked = link_schemes(query, store) if store else []
    facts = store.facts(linked) if linked else []

    if not facts:
        if mode == "graph":
            return []
        return _tag(P.retrieve(query, "hybrid_rerank", k), "fallback_no_scheme" if not linked else "fallback_no_facts", linked)

    chunks, _ = P._load()
    docs = {f["doc_id"] for f in facts}
    ev = {f["chunk_id"] for f in facts if f["chunk_id"] in chunks}
    wanted = detect_relations(query)
    intent_ev = {f["chunk_id"] for f in facts if f["rel"] in wanted and f["chunk_id"] in chunks}

    def order(ids):
        return sorted(ids, key=lambda c: (-(c in intent_ev), -_lex(query, chunks[c]["text"])))

    if mode == "graph":
        ids = order(ev)[:k]
        return _tag([P.Hit(chunks[c], round(1.0 - i / (len(ids) + 1), 3), {"graph": i + 1}) for i, c in enumerate(ids)],
                    "graph", linked)

    base = P.retrieve(query, "hybrid", max(s.candidate_k * 2, k * 4))
    scoped = [h for h in base if h.chunk["doc_id"] in docs]
    if len(scoped) < min(k, 3):  # the scheme's documents hardly match: do not hide other evidence
        return _tag(P.retrieve(query, "hybrid_rerank", k), "fallback_scope_too_narrow", linked)

    seen = {h.chunk["chunk_id"] for h in scoped}
    extras = [chunks[c] for c in order(ev - seen)[:10]]
    pool = ([h.chunk for h in scoped] + extras)[: s.candidate_k]
    out = []
    for c, sc in rerank(query, pool, len(pool)):
        cid = c["chunk_id"]
        bonus = (0.1 if cid in ev else 0.0) + (0.1 if cid in intent_ev else 0.0)
        out.append(P.Hit(c, sc + bonus, {"rerank_score": round(sc, 4), "graph_evidence": int(cid in ev)}))
    out.sort(key=lambda h: -h.score)
    return _tag(out[:k], "scoped", linked)
