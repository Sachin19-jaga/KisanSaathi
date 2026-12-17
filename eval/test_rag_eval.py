import json
import math

import pytest

from eval import rag_metrics as M
from eval import rag_questions as RQ
from eval import rag_eval as RE
from generation import answer as ans
from retrieval.pipeline import Hit

CH = {
    "a1": {"chunk_id": "a1", "doc_id": "pmk", "page": 1, "language": "en", "extraction": "text", "title": "PMK",
           "text": "PM-KISAN gives Rs 6,000 per year in three instalments."},
    "a2": {"chunk_id": "a2", "doc_id": "pmk", "page": 2, "language": "en", "extraction": "text", "title": "PMK",
           "text": "Land records and Aadhaar are required."},
    "g1": {"chunk_id": "g1", "doc_id": "go", "page": 5, "language": "ta", "extraction": "ocr", "title": "GO",
           "text": "நுண்ணீர்ப் பாசனத்திற்கு 100 சதவீத மானியம் வழங்கப்படும்."},
}


# ---------------- metrics ----------------
def test_retrieval_metrics():
    gold = {("a", 1), ("b", 2)}
    m = M.retrieval_metrics([("c", 1), ("a", 1), ("d", 9), ("b", 2)], gold)
    assert (m["hit@1"], m["hit@3"], m["recall@3"], m["all@3"], m["all@5"]) == (0.0, 1.0, 0.5, 0.0, 1.0)
    assert m["mrr"] == 0.5
    perfect = M.retrieval_metrics([("a", 1), ("b", 2)], gold)
    assert perfect["ndcg@5"] == pytest.approx(1.0)
    assert M.retrieval_metrics([("z", 1)], gold)["mrr"] == 0.0


def test_page_ranking_dedupes_pages_in_order():
    r = M.page_ranking([CH["a1"], CH["a1"], CH["g1"], CH["a2"]])
    assert r == [("pmk", 1), ("go", 5), ("pmk", 2)]


def test_keyword_score_handles_commas_and_tamil_digits():
    assert M.keyword_score("It pays Rs 6,000 per year [1]", ["6000", "per year"]) == 1.0
    assert M.keyword_score("ரூ. ௬௦௦௦ வழங்கப்படும்", ["6000"]) == 1.0
    assert M.keyword_score("nothing relevant", ["6000", "instalments"]) == 0.0
    assert math.isnan(M.keyword_score("x", []))


def test_number_grounding_flags_invented_figures():
    ctx = "Rs 6,000 per year in 3 instalments. Order 142 dated 15.03.2024"
    g = M.number_grounding("You get Rs 6,000 [1], order 142, but also Rs 8,000 [2].", ctx)
    assert g["ungrounded"] == ["8000"] and g["ungrounded_rate"] == pytest.approx(1 / 3)
    assert M.number_grounding("No figures here [1].", ctx)["ungrounded_rate"] == 0.0


def test_threshold_suggestion_separates_scores():
    t = M.suggest_threshold([0.9, 0.8, 0.7, 0.6], [0.1, 0.2, 0.3])
    assert 0.3 < t["threshold"] <= 0.6 and t["balanced_acc"] == 1.0 and t["reliable"] is False
    assert M.suggest_threshold([0.9], [])["threshold"] is None


def test_refusal_and_citation_metrics():
    assert M.is_refusal("I could not find this in the documents.", True)
    assert M.is_refusal("anything", False)
    assert not M.is_refusal("It pays Rs 6000 [1].", True)
    cm = M.citation_metrics([{"doc_id": "pmk", "page": 1}, {"doc_id": "x", "page": 9}], {("pmk", 1)})
    assert cm == {"has_citation": 1.0, "cite_precision": 0.5, "cite_hit": 1.0}
    assert M.citation_metrics([], {("pmk", 1)})["has_citation"] == 0.0


# ---------------- question tooling ----------------
def test_parse_json_obj_handles_fences_and_noise():
    assert RQ.parse_json_obj('```json\n{"question": "q", "answer": "a", "keywords": ["1"]}\n```')["question"] == "q"
    assert RQ.parse_json_obj("sure! {\"question\": \"q\"} done")["question"] == "q"
    assert RQ.parse_json_obj("no json") is None


def test_sample_chunks_spreads_over_documents():
    chunks = [{"chunk_id": f"{d}{i}", "doc_id": d, "text": "x" * 300} for d in "AB" for i in range(10)]
    chunks.append({"chunk_id": "tiny", "doc_id": "A", "text": "short"})
    s = RQ.sample_chunks(chunks, 6)
    assert len(s) == 6 and {c["doc_id"] for c in s} == {"A", "B"} and all(c["chunk_id"] != "tiny" for c in s)


def test_validate_catches_bad_questions(tmp_path):
    def q(i, **kw):
        base = {"id": i, "question": "How much is paid?", "language": "en", "type": "single_hop",
                "gold": [{"doc_id": "pmk", "page": 1}], "gold_answer": "6000", "answer_keywords": ["6000"], "notes": ""}
        return {**base, **kw}

    rows = [q("q1"), q("q1"),  # duplicate id
            q("q2", gold=[{"doc_id": "pmk", "page": 99}]),  # page without chunks
            q("q3", type="multi_hop"),  # one gold page only
            q("q4", type="unanswerable"),  # gold must be empty
            q("q5", language="ta"),  # script mismatch
            q("q6", answer_keywords=[]),
            q("q7", question="நுண்ணீர்ப் பாசன மானியம் எவ்வளவு?", language="ta", gold=[{"doc_id": "pmk", "page": 2}])]
    p = tmp_path / "q.jsonl"
    RQ.write_jsonl(p, rows)
    errors, summary = RQ.validate(p, CH)
    text = "\n".join(errors)
    for needle in ("q1: duplicate", "q2: gold page pmk:99", "q3: multi_hop", "q4: unanswerable", "q5: language", "q6: add answer_keywords"):
        assert needle in text
    assert summary["cross_lingual"] == 1  # q7: Tamil question, English gold page


# ---------------- runners (fake retriever / answerer) ----------------
def _hit(cid, score=0.5):
    return Hit(CH[cid], score)


def test_run_retrieval_and_report():
    qs = [
        {"id": "q1", "question": "income support", "language": "en", "type": "single_hop", "gold": [{"doc_id": "pmk", "page": 1}]},
        {"id": "q2", "question": "மானியம்", "language": "ta", "type": "single_hop", "gold": [{"doc_id": "pmk", "page": 2}]},
        {"id": "q3", "question": "tractor registration", "language": "en", "type": "unanswerable", "gold": []},
    ]

    def fake(query, mode, k):
        if query == "income support":
            return [_hit("a1", 0.9), _hit("a2", 0.4)]
        if query == "மானியம்":
            return [_hit("g1", 0.6), _hit("a2", 0.5)]
        return [_hit("a2", 0.05)]

    rows, scores = RE.run_retrieval(qs, ["bm25", "hybrid_rerank"], CH, retrieve_fn=fake)
    r = {(x["id"], x["mode"]): x for x in rows}
    assert r[("q1", "bm25")]["hit@1"] == 1.0 and r[("q2", "bm25")]["hit@1"] == 0.0 and r[("q2", "bm25")]["hit@3"] == 1.0
    assert "cross_lingual" in r[("q2", "bm25")]["tags"] and "cross_lingual" not in r[("q1", "bm25")]["tags"]
    assert scores == {"pos": [0.9, 0.6], "neg": [0.05]}
    text = RE.retrieval_report(rows, scores)
    assert "hybrid_rerank" in text and "cross_lingual" in text and "threshold" in text


def test_run_answers_scores_citations_refusals_and_hallucinated_numbers():
    qs = [
        {"id": "q1", "question": "How much per year?", "language": "en", "type": "single_hop",
         "gold": [{"doc_id": "pmk", "page": 1}], "gold_answer": "Rs 6000", "answer_keywords": ["6000"]},
        {"id": "q2", "question": "How much per year?", "language": "en", "type": "single_hop",
         "gold": [{"doc_id": "pmk", "page": 1}], "gold_answer": "Rs 6000", "answer_keywords": ["6000"]},
        {"id": "q3", "question": "Register a tractor?", "language": "en", "type": "unanswerable", "gold": []},
    ]
    src = [{"doc_id": "pmk", "page": 1, "snippet": "x"}]
    cite = [{"doc_id": "pmk", "page": 1}]
    replies = {
        "q1": {"answer": "Rs 6,000 per year [1].", "found": True, "citations": cite, "sources": src},
        "q2": {"answer": "Rs 9,000 per year.", "found": True, "citations": [], "sources": src},
        "q3": {"answer": "I could not find this.", "found": False, "citations": [], "sources": []},
    }
    ids = iter(["q1", "q2", "q3"])
    rows = RE.run_answers(qs, "hybrid", CH, judge_fn=lambda q, a: "correct", answer_fn=lambda *a, **k: replies[next(ids)])
    r = {x["id"]: x for x in rows}
    assert r["q1"]["keyword_score"] == 1.0 and r["q1"]["cite_hit"] == 1.0 and r["q1"]["ungrounded_numbers"] == 0.0
    assert r["q2"]["keyword_score"] == 0.0 and r["q2"]["has_citation"] == 0.0 and r["q2"]["ungrounded_list"] == ["9000"]
    assert r["q3"]["correct_refusal"] == 1.0
    assert "9000" in RE.answers_report(rows) and r["q1"]["judge"] == "correct"


# ---------------- citation retry (needs scripts/apply_phase3_patch.py) ----------------
def test_citation_retry_when_model_forgets(monkeypatch):
    import inspect

    if "citation_retry" not in inspect.getsource(ans):
        pytest.skip("Phase 3 patch not applied")
    monkeypatch.setattr(ans, "retrieve", lambda *a, **k: [_hit("a1", 0.9)])
    calls = []

    def fake_llm(messages):
        calls.append(messages)
        return "It pays Rs 6000 per year." if len(calls) == 1 else "It pays Rs 6000 per year [1]."

    monkeypatch.setattr(ans, "call_ollama", fake_llm)
    out = ans.answer_question("How much does PM-KISAN pay?", mode="hybrid")
    assert len(calls) == 2 and out["citation_ok"] and out["citation_retry"] and out["citations"][0]["doc_id"] == "pmk"

    calls.clear()
    monkeypatch.setattr(ans, "call_ollama", lambda m: calls.append(m) or "It pays Rs 6000 per year [1].")
    out = ans.answer_question("How much does PM-KISAN pay?", mode="hybrid")
    assert len(calls) == 1 and out["citation_ok"] and not out["citation_retry"]


def test_dev_test_split_is_stable_and_roughly_60_40():
    ids = [f"q{i:03d}" for i in range(200)]
    sp = [RE.split_of(i) for i in ids]
    assert sp == [RE.split_of(i) for i in ids]
    assert 0.5 < sp.count("dev") / len(sp) < 0.7
