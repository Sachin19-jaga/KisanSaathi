"""Phase 2 tests. Run with fake backends (no model downloads):
    EMBEDDING_BACKEND=hash RERANKER_BACKEND=none pytest -q eval/test_rag.py"""
import json

import pytest
from fastapi.testclient import TestClient

from config import get_settings
from generation import answer as ans
from generation.prompt import build_messages, detect_language
from retrieval import embed, pipeline
from retrieval.hybrid import rrf_fuse
from retrieval.tokenize import tokenize

CHUNKS = [
    ("pmk_p1_c0", "pm_kisan", "PM-KISAN Guidelines", 1, "en", "text",
     "PM-KISAN provides income support of Rs 6000 per year to eligible farmer families in three equal instalments."),
    ("pmk_p2_c1", "pm_kisan", "PM-KISAN Guidelines", 2, "en", "text",
     "Eligible beneficiaries must submit Aadhaar number, bank account details and land records to the village officer."),
    ("go_p3_c2", "go_142", "TN Government Order 142", 3, "ta", "ocr",
     "விவசாயிகள் நுண்ணீர்ப் பாசன அமைப்புகளுக்கு சிறு விவசாயிகளுக்கு 100 சதவீத மானியம் வழங்கப்படும்."),
    ("go_p4_c3", "go_142", "TN Government Order 142", 4, "ta", "ocr",
     "பயிர்க் காப்பீட்டுத் திட்டத்தில் சம்பா பருவத்திற்கு காப்பீட்டுக் கட்டணம் 2 சதவீதம் ஆகும்."),
]


@pytest.fixture()
def env(tmp_path, monkeypatch):
    data = tmp_path / "data"
    (data / "processed").mkdir(parents=True)
    with (data / "processed" / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for cid, doc, title, page, lang, ext, text in CHUNKS:
            f.write(json.dumps({"chunk_id": cid, "doc_id": doc, "title": title, "page": page, "language": lang,
                                "extraction": ext, "text": text, "needs_review": ext == "ocr"}, ensure_ascii=False) + "\n")
    monkeypatch.setenv("DATA_DIR", str(data))
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("RERANKER_BACKEND", "none")
    get_settings.cache_clear()
    embed._embedder = None
    pipeline._state.clear()
    yield data
    get_settings.cache_clear()
    embed._embedder = None
    pipeline._state.clear()


# ---------- tokenizer / fusion ----------
def test_tamil_tokens_keep_vowel_signs_and_add_stem():
    toks = tokenize("விவசாயிகளுக்கு மானியம்")
    assert "விவசாயிகளுக்கு" in toks and "மானியம்" in toks
    assert "விவசாயிக" in toks  # 5-grapheme prefix stem


def test_rrf_prefers_items_found_by_both_retrievers():
    fused = rrf_fuse({"vector": [("a", .9), ("b", .8), ("c", .7)], "bm25": [("c", 5), ("d", 4), ("a", 3)]})
    order = [i for i, _, _ in fused]
    assert order[:2] == ["a", "c"] and set(order) == {"a", "b", "c", "d"}
    assert dict((i, r) for i, _, r in fused)["a"] == {"vector": 1, "bm25": 3}


# ---------- indexing ----------
def test_index_is_incremental(env):
    from retrieval.index import build_index

    assert build_index()["embedded"] == 4
    assert build_index() == {"total": 4, "embedded": 0, "removed": 0}

    p = env / "processed" / "chunks.jsonl"
    rows = [json.loads(l) for l in p.open(encoding="utf-8")]
    rows[0]["text"] += " Updated."          # changed chunk
    rows.pop()                               # removed chunk
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    assert build_index() == {"total": 3, "embedded": 1, "removed": 1}


# ---------- retrieval ----------
def test_retrieval_modes(env):
    from retrieval.index import build_index

    build_index()
    q = "income support per year for farmer families"
    assert pipeline.retrieve(q, "bm25", 2)[0].chunk["chunk_id"] == "pmk_p1_c0"
    assert pipeline.retrieve(q, "vector", 2)[0].chunk["chunk_id"] == "pmk_p1_c0"
    hy = pipeline.retrieve(q, "hybrid", 3)
    assert hy[0].chunk["chunk_id"] == "pmk_p1_c0" and set(hy[0].ranks) == {"vector", "bm25"}
    assert pipeline.retrieve(q, "hybrid_rerank", 2)[0].chunk["chunk_id"] == "pmk_p1_c0"
    with pytest.raises(ValueError):
        pipeline.retrieve(q, "bogus_mode")


def test_tamil_inflected_query_matches_via_stem(env):
    from retrieval.index import build_index

    build_index()
    hits = pipeline.retrieve("விவசாயிகளுக்கு மானியம் எவ்வளவு", "bm25", 2)
    assert hits and hits[0].chunk["chunk_id"] == "go_p3_c2"


# ---------- prompt / answer ----------
def test_prompt_marks_scanned_pages_and_language():
    h = pipeline.Hit(dict(zip(("chunk_id", "doc_id", "title", "page", "language", "extraction", "text"), CHUNKS[2])), 0.9)
    msgs = build_messages("மானியம் எவ்வளவு?", [h], detect_language("மானியம் எவ்வளவு?"))
    assert "Tamil" in msgs[0]["content"] and "[1] TN Government Order 142 (page 3, scanned page)" in msgs[1]["content"]
    assert detect_language("What is the subsidy?") == "en"


def test_answer_cites_and_adds_ocr_note(env, monkeypatch):
    from retrieval.index import build_index

    build_index()
    monkeypatch.setattr(ans, "call_ollama", lambda m: "சிறு விவசாயிகளுக்கு 100 சதவீத மானியம் கிடைக்கும் [1].")
    out = ans.answer_question("நுண்ணீர்ப் பாசன மானியம் எவ்வளவு", mode="hybrid", k=3)
    assert out["found"] and out["language"] == "ta"
    assert [c["n"] for c in out["citations"]] == [1] and out["notes"][0].startswith("சில விவரங்கள்")


def test_answer_not_found_does_not_call_llm(env, monkeypatch):
    monkeypatch.setattr(ans, "retrieve", lambda *a, **k: [])
    monkeypatch.setattr(ans, "call_ollama", lambda m: pytest.fail("LLM must not be called"))
    out = ans.answer_question("How do I register a tractor?")
    assert out["found"] is False and "could not find" in out["answer"]


def test_weak_rerank_score_triggers_not_found(env, monkeypatch):
    monkeypatch.setenv("RERANKER_BACKEND", "cross-encoder")
    get_settings.cache_clear()
    weak = pipeline.Hit(dict(zip(("chunk_id", "doc_id", "title", "page", "language", "extraction", "text"), CHUNKS[0])), 0.02)
    monkeypatch.setattr(ans, "retrieve", lambda *a, **k: [weak])
    monkeypatch.setattr(ans, "call_ollama", lambda m: pytest.fail("LLM must not be called"))
    assert ans.answer_question("unrelated question about tractors")["found"] is False


def test_cited_numbers_parsing():
    assert ans.cited_numbers("Yes [1][3] and also [2, 3]; bogus [9].", 3) == [1, 3, 2]


# ---------- API ----------
def test_api_endpoints(env, monkeypatch):
    from api.main import app
    from retrieval.index import build_index

    build_index()
    c = TestClient(app)
    r = c.get("/search", params={"q": "income support farmer", "mode": "bm25", "k": 2})
    assert r.status_code == 200 and r.json()[0]["chunk_id"] == "pmk_p1_c0"
    assert c.get("/search", params={"q": "income", "mode": "bogus_mode"}).status_code == 422

    monkeypatch.setattr(ans, "call_ollama", lambda m: "It pays Rs 6000 per year [1].")
    r = c.post("/ask", json={"question": "How much income support does PM-KISAN give?", "mode": "hybrid"})
    assert r.status_code == 200 and r.json()["found"] and r.json()["citations"][0]["doc_id"] == "pm_kisan"

    def boom(m):
        raise ans.LLMUnavailable("down")

    monkeypatch.setattr(ans, "call_ollama", boom)
    assert c.post("/ask", json={"question": "How much income support?", "mode": "hybrid"}).status_code == 503
    assert c.post("/ask", json={"question": "x"}).status_code == 422


def test_missing_chunks_gives_409(env):
    from api.main import app

    (env / "processed" / "chunks.jsonl").unlink()
    r = TestClient(app).get("/search", params={"q": "income", "mode": "bm25"})
    assert r.status_code == 409
