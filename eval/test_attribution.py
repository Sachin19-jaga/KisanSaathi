
import pytest

from config import get_settings
from eval import rag_eval as RE
from generation import answer as ans
from generation import attribution as A
from retrieval import embed
from retrieval.pipeline import Hit


def chunk(cid, doc, page, text, ext="text"):
    return {
        "chunk_id": cid,
        "doc_id": doc,
        "page": page,
        "title": doc,
        "language": "en",
        "extraction": ext,
        "text": text,
    }


P1 = chunk(
    "c1",
    "pmk",
    1,
    "PM-KISAN provides income support of Rs 6000 per year to eligible farmer families."
)

P2 = chunk(
    "c2",
    "pmk",
    2,
    "The amount is paid in three equal instalments directly into the bank account of the beneficiary."
)

P3 = chunk(
    "c3",
    "pmk",
    3,
    "Land records and Aadhaar number must be submitted to the village revenue officer."
)

HITS = [
    Hit(P1, .9),
    Hit(P2, .8),
    Hit(P3, .7),
]


@pytest.fixture(autouse=True)
def lexical(monkeypatch):
    monkeypatch.setenv("ATTRIBUTION_METHOD", "lexical")
    monkeypatch.setenv("EMBEDDING_BACKEND", "hash")
    get_settings.cache_clear()
    embed._embedder = None

    yield

    get_settings.cache_clear()
    embed._embedder = None


def test_sentence_split_keeps_abbreviations_together():
    assert A.split_sentences(
        "The scheme pays Rs. 6,000 per year. Apply at the village office."
    ) == [
        "The scheme pays Rs. 6,000 per year.",
        "Apply at the village office.",
    ]

    assert len(
        A.split_sentences("ரூ. 6,000 வழங்கப்படும். விண்ணப்பிக்கவும்.")
    ) == 2

    assert len(
        A.split_sentences("அரசாணை எண். 142 நாள் 15.03.2024 ஆகும்.")
    ) == 1


def test_wrong_citation_is_replaced_by_the_supporting_passage():
    text = (
        "The money is paid in three equal instalments "
        "into the bank account [1]."
    )

    out, used, det = A.repair_citations(text, HITS)

    assert out.endswith("[2].")
    assert used == [2]
    assert det[0]["changed"]
    assert det[0]["model"] == [1]


def test_correct_model_citation_is_kept():
    out, used, det = A.repair_citations(
        "It gives income support of Rs 6000 per year [1].",
        HITS,
    )

    assert out == "It gives income support of Rs 6000 per year [1]."
    assert not det[0]["changed"]


def test_missing_citations_are_added_per_sentence():
    text = (
        "Farmers get Rs 6000 per year. "
        "They must submit Aadhaar number and land records "
        "to the village officer."
    )

    out, used, det = A.repair_citations(text, HITS)

    assert "Rs 6000 per year [1]." in out
    assert "village officer [3]." in out
    assert used == [1, 3]


def test_unsupported_sentence_removes_model_citation_and_is_flagged():
    out, used, det = A.repair_citations(
        "Tractors need yearly insurance purchase [2].",
        HITS,
    )

    assert det[0]["weak"]
    assert det[0]["final"] == []
    assert det[0]["unsupported"]
    assert "[" not in out
    assert used == []

    out2, used2, det2 = A.repair_citations(
        "I could not find this in the documents.",
        HITS,
    )

    assert det2[0]["weak"]
    assert "[" not in out2
    assert used2 == []


def test_ties_keep_the_models_citation(monkeypatch):
    twin = [
        Hit(
            chunk(
                "a",
                "d",
                1,
                "Aadhaar number and bank account details are required.",
            ),
            .9,
        ),
        Hit(
            chunk(
                "b",
                "d",
                2,
                "Aadhaar number and bank account details are required.",
            ),
            .8,
        ),
    ]

    out, _, det = A.repair_citations(
        "Aadhaar number and bank account details are required [2].",
        twin,
    )

    assert out.endswith("[2].")
    assert not det[0]["changed"]


def test_multiline_answers_keep_their_structure():
    text = (
        "- Rs 6000 per year [3]\n"
        "- Paid in three equal instalments [1]"
    )

    out, _, _ = A.repair_citations(text, HITS)

    assert out.splitlines()[0].endswith("[1]")
    assert out.splitlines()[1].endswith("[2]")
    assert out.count("\n") == 1


def test_hybrid_method_runs_with_embeddings(monkeypatch):
    monkeypatch.setenv("ATTRIBUTION_METHOD", "hybrid")
    get_settings.cache_clear()

    out, used, _ = A.repair_citations(
        "The money is paid in three equal instalments "
        "into the bank account [3].",
        HITS,
    )

    assert used == [2]


def test_answer_question_exposes_raw_and_repaired(monkeypatch):
    monkeypatch.setattr(
        ans,
        "retrieve",
        lambda *a, **k: HITS,
    )

    monkeypatch.setattr(
        ans,
        "call_ollama",
        lambda m: (
            "It is paid in three equal instalments "
            "into the bank account [1]."
        ),
    )

    out = ans.answer_question(
        "How is PM-KISAN paid?",
        mode="hybrid",
    )

    assert out["answer_raw"].endswith("[1].")
    assert out["answer"].endswith("[2].")
    assert [c["page"] for c in out["citations"]] == [2]
    assert out["citation_ok"]
    assert out["attribution"][0]["changed"]


def test_attribution_can_be_disabled(monkeypatch):
    monkeypatch.setenv("ATTRIBUTION_ENABLED", "false")
    get_settings.cache_clear()

    monkeypatch.setattr(
        ans,
        "retrieve",
        lambda *a, **k: HITS,
    )

    monkeypatch.setattr(
        ans,
        "call_ollama",
        lambda m: "It is paid in three equal instalments [1].",
    )

    out = ans.answer_question(
        "How is PM-KISAN paid?",
        mode="hybrid",
    )

    assert out["answer"] == out["answer_raw"]
    assert out["attribution"] == []


def test_eval_reports_raw_vs_repaired_citation_metrics():
    q = [
        {
            "id": "q1",
            "question": "How is it paid?",
            "language": "en",
            "type": "single_hop",
            "gold": [{"doc_id": "pmk", "page": 2}],
            "gold_answer": "three instalments",
            "answer_keywords": ["three"],
        }
    ]

    src = [
        {"n": i, "doc_id": "pmk", "page": i, "snippet": "x"}
        for i in (1, 2, 3)
    ]

    reply = {
        "answer": "Paid in three equal instalments [2].",
        "answer_raw": "Paid in three equal instalments [1].",
        "found": True,
        "sources": src,
        "citations": [src[1]],
    }

    row = RE.run_answers(
        q,
        "hybrid",
        {},
        answer_fn=lambda *a, **k: reply,
    )[0]

    assert row["raw_cite_hit"] == 0.0
    assert row["cite_hit"] == 1.0
    assert row["raw_cite_precision"] == 0.0


def test_pm_kisan_question_rejects_unrelated_well_subsidy_citation():
    pm_kisan = Hit(
        chunk(
            "pm1",
            "pmk",
            2,
            "PM-KISAN provides income support of Rs 6000 per year "
            "to eligible farmer families.",
        ),
        .98,
    )

    well_subsidy = Hit(
        chunk(
            "go96",
            "go",
            96,
            "Well construction subsidy is Rs 1.20 lakh "
            "for small and marginal farmers.",
        ),
        .13,
    )

    hits = [pm_kisan, well_subsidy]

    question = (
        "How much financial assistance does PM-KISAN "
        "provide to eligible farmers per year?"
    )

    answer = "PM-KISAN provides Rs 6000 per year to eligible farmers [2]."

    out, used, details = A.repair_citations(
        answer,
        hits,
        question=question,
    )

    assert out.endswith("[1].")
    assert used == [1]
    assert details[0]["final"] == [1]
    assert details[0]["changed"]


def test_question_relevance_is_recorded():
    question = "How much does PM-KISAN provide per year?"

    out, used, details = A.repair_citations(
        "PM-KISAN provides Rs 6000 per year [1].",
        HITS,
        question=question,
    )

    assert "question_relevance" in details[0]
    assert details[0]["question_relevance"] > 0
