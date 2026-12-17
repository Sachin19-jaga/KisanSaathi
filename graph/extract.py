"""Local LLM fact extraction (Ollama only, no paid APIs).

    python -m graph.extract --limit 20                 # trial run on 20 relevant chunks
    python -m graph.extract --model qwen2.5:7b         # better model if your RAM allows
    python -m graph.extract --only pm_kisan            # one document
Resumable: results are cached per (chunk text, model, prompt version) in data/graph/extractions.jsonl,
so you can stop and continue (run it overnight; a 3B model on CPU needs roughly 20-60 s per chunk).

Optional data/graph/doc_schemes.json {"doc_id": "PM-KISAN"} gives the default scheme for documents whose
passages rarely repeat the scheme name (continuation pages).
"""
import argparse
import hashlib
import json
import logging
import re
import time
from pathlib import Path

import httpx

from config import get_settings
from graph.grounding import verify_fact
from graph.schema import EXTRACTION_SCHEMA, RELATIONS
from retrieval.store import load_chunks

log = logging.getLogger("graph.extract")
PROMPT_VERSION = "v1"
OUT = lambda: Path(get_settings().data_dir) / "graph" / "extractions.jsonl"  # noqa: E731
KEYWORDS = re.compile(
    r"scheme|subsid|benefit|eligib|farmer|instal|assistance|beneficiar|apply|document|certificate|department|"
    r"rs\.?\s*\d|₹|lakh|திட்ட|மானிய|தகுதி|விவசாய|ரூ|லட்ச|தவணை|பயனாளி|ஆவண|துறை", re.I)

PROMPT = """You extract facts about Indian government agriculture schemes from ONE passage.
Return JSON: {{"facts": [{{"scheme": "...", "relation": "...", "object": "...", "evidence": "..."}}]}}

Relations:
- OFFERS: a benefit, subsidy or amount the scheme gives
- REQUIRES_ELIGIBILITY: who can or cannot get it (conditions)
- REQUIRES_DOC: documents needed to apply
- ADMINISTERED_BY: department or agency that runs it
- TARGETS: beneficiary group (e.g. small farmers, women farmers)

Rules:
- scheme: the scheme named in the passage{default_clause}. If no scheme is named, return {{"facts": []}}.
- object: a short phrase copied from the passage (max 15 words), in the passage's own language. Keep numbers and units exactly as written.
- evidence: one sentence or clause copied EXACTLY from the passage that states the fact.
- Only facts stated in the passage. Never guess. If there is nothing, return {{"facts": []}}.

Example 1
Passage: Under PM-KISAN, an income support of Rs 6,000 per year is given to eligible farmer families in three equal instalments.
Output: {{"facts": [{{"scheme": "PM-KISAN", "relation": "OFFERS", "object": "income support of Rs 6,000 per year", "evidence": "an income support of Rs 6,000 per year is given to eligible farmer families"}}, {{"scheme": "PM-KISAN", "relation": "TARGETS", "object": "eligible farmer families", "evidence": "given to eligible farmer families in three equal instalments"}}]}}

Example 2
Passage: பிஎம் கிசான் திட்டத்தின் கீழ் தகுதியுள்ள விவசாயக் குடும்பங்களுக்கு ஆண்டுக்கு ரூ. 6,000 வழங்கப்படும்.
Output: {{"facts": [{{"scheme": "பிஎம் கிசான்", "relation": "OFFERS", "object": "ஆண்டுக்கு ரூ. 6,000", "evidence": "தகுதியுள்ள விவசாயக் குடும்பங்களுக்கு ஆண்டுக்கு ரூ. 6,000 வழங்கப்படும்"}}]}}

Passage:
{text}
Output:"""


def relevant(chunk: dict) -> bool:
    return len(chunk["text"]) >= 120 and bool(KEYWORDS.search(chunk["text"]))


def chunk_key(chunk: dict, model: str) -> str:
    return hashlib.md5(f"{PROMPT_VERSION}|{model}|{chunk['text']}".encode("utf-8")).hexdigest()


def call_llm(prompt: str, model: str) -> str:
    s = get_settings()
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False,
            "keep_alive": "30m", "format": EXTRACTION_SCHEMA,
            "options": {"temperature": 0.0, "num_ctx": 4096, "num_predict": 500}}
    try:
        r = httpx.post(f"{s.ollama_base_url}/api/chat", json=body, timeout=s.llm_timeout)
        if r.status_code == 400:  # older Ollama without JSON-schema support: fall back to plain JSON mode
            body["format"] = "json"
            r = httpx.post(f"{s.ollama_base_url}/api/chat", json=body, timeout=s.llm_timeout)
        r.raise_for_status()
        return r.json()["message"]["content"]
    except httpx.HTTPError as e:
        raise RuntimeError(f"Ollama call failed: {e}") from e


def parse_facts(raw: str) -> list[dict]:
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", raw, flags=re.S)
    try:
        facts = json.loads(m.group(0)).get("facts", []) if m else []
    except (json.JSONDecodeError, AttributeError):
        return []
    out = []
    for f in facts if isinstance(facts, list) else []:
        if isinstance(f, dict) and f.get("relation") in RELATIONS:
            out.append({k: str(f.get(k, "")).strip() for k in ("scheme", "relation", "object", "evidence")})
    return out


def extract_chunk(chunk: dict, model: str, default_scheme: str | None = None, llm=call_llm) -> dict:
    clause = f" (if the passage does not name one, use: {default_scheme})" if default_scheme else ""
    prompt = PROMPT.format(default_clause=clause, text=chunk["text"][:2500])
    rec = {"chunk_id": chunk["chunk_id"], "doc_id": chunk["doc_id"], "page": chunk["page"], "model": model,
           "key": chunk_key(chunk, model), "language": chunk["language"], "extraction": chunk["extraction"],
           "facts": [], "dropped": [], "error": None}
    try:
        raw = parse_facts(llm(prompt, model))
    except Exception as e:  # noqa: BLE001
        rec["error"] = str(e)[:200]
        return rec
    for f in raw:
        if not f["scheme"] and default_scheme:
            f["scheme"] = default_scheme
        ok, reason = verify_fact(f, chunk["text"], default_scheme)
        (rec["facts"] if ok else rec["dropped"]).append(f if ok else {**f, "reason": reason})
    return rec


def load_done(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    done = {}
    for line in path.open(encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if not r.get("error"):
                done[r["key"]] = r
    return done


def run(model: str, limit: int | None, only: str, resume: bool = True, llm=call_llm) -> dict:
    chunks = [c for c in load_chunks().values() if relevant(c) and only in c["doc_id"]]
    base = Path(get_settings().data_dir) / "graph"
    base.mkdir(parents=True, exist_ok=True)
    ds_path = base / "doc_schemes.json"
    doc_schemes = json.loads(ds_path.read_text(encoding="utf-8")) if ds_path.exists() else {}
    if not ds_path.exists():
        ds_path.write_text(json.dumps({d: "" for d in sorted({c["doc_id"] for c in chunks})}, indent=2), encoding="utf-8")
        log.info("Created %s: fill in a default scheme per document (e.g. \"PM-KISAN\") for better extraction", ds_path)

    done = load_done(OUT()) if resume else {}
    todo = [c for c in chunks if chunk_key(c, model) not in done]
    if limit:
        todo = todo[:limit]
    log.info("%d relevant chunks, %d already extracted, %d to do with %s", len(chunks), len(done), len(todo), model)
    kept = dict(done)
    t0 = time.time()
    with OUT().open("a", encoding="utf-8") as f:
        for i, c in enumerate(todo, 1):
            rec = extract_chunk(c, model, doc_schemes.get(c["doc_id"]) or None, llm)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if not rec["error"]:
                kept[rec["key"]] = rec
            log.info("[%d/%d] %s p%s facts=%d dropped=%d %s (%.0fs elapsed)", i, len(todo), c["doc_id"], c["page"],
                     len(rec["facts"]), len(rec["dropped"]), rec["error"] or "", time.time() - t0)
    recs = list(kept.values())
    n_ok, n_drop = sum(len(r["facts"]) for r in recs), sum(len(r["dropped"]) for r in recs)
    return {"chunks_done": len(recs), "facts_kept": n_ok, "facts_dropped": n_drop,
            "keep_rate": round(n_ok / max(n_ok + n_drop, 1), 2)}


def main() -> None:
    logging.basicConfig(level="INFO", format="%(levelname)s %(message)s")
    s = get_settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=s.extraction_model or s.answer_model)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--no-resume", action="store_true")
    a = ap.parse_args()
    print(run(a.model, a.limit or None, a.only, not a.no_resume))


if __name__ == "__main__":
    main()
