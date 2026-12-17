
import csv
import json
import sys
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from config import get_settings
from graph import approve as AP
from graph.resolve import build_graph, load_aliases
from retrieval import embed, graph_retrieval as GR, graph_store as GS, pipeline


CHUNKS = {
    "pmk_p1": ("pmk", 1, "PM-KISAN provides income support of Rs 6,000 per year to eligible farmer families in three equal instalments of Rs 2,000."),
    "pmk_p2": ("pmk", 2, "Eligible farmers must submit Aadhaar number, bank account details and land records to the village revenue officer."),
    "pmk_p3": ("pmk", 3, "The scheme is administered by the Department of Agriculture and Farmers Welfare."),
    "go_p1": ("go", 1, "Government order sanctions a subsidy of Rs 1.20 lakh per year for construction of a new irrigation well for small farmers."),
    "go_p2": ("go", 2, "The subsidy for the well scheme per year is released in two instalments after inspection of the well by the department."),
    "go_p3": ("go", 3, "Documents required for the well subsidy are land records, electricity connection proof and a bank passbook."),
    "kcc_p1": ("kcc", 1, "Kisan Credit Card provides short term credit limit to farmers for cultivation expenses."),
}


def F(scheme, rel, obj, evidence):
    return {
        "scheme": scheme,
        "relation": rel,
        "object": obj,
        "evidence": evidence
    }


def rec(cid, facts):
    doc, page, _ = CHUNKS[cid]
    return {
        "chunk_id": cid,
        "doc_id": doc,
        "page": page,
        "model": "t",
        "extraction": "text",
        "language": "en",
        "facts": facts
    }


RECS = [
    rec("pmk_p1", [
        F("PM-KISAN", "OFFERS", "income support of Rs 6,000 per year",
          "income support of Rs 6,000 per year to eligible farmer families")
    ]),
    rec("pmk_p2", [
        F("PM-KISAN", "REQUIRES_DOC",
          "Aadhaar number, bank account details and land records",
          "submit Aadhaar number, bank account details and land records")
    ]),
    rec("pmk_p3", [
        F("PM-KISAN", "ADMINISTERED_BY",
          "Department of Agriculture and Farmers Welfare",
          "administered by the Department of Agriculture and Farmers Welfare")
    ]),
    rec("go_p1", [
        F("Well subsidy scheme", "OFFERS",
          "subsidy of Rs 1.20 lakh per year",
          "subsidy of Rs 1.20 lakh per year for construction of a new irrigation well")
    ]),
    rec("kcc_p1", [
        F("Kisan Credit Card", "OFFERS",
          "short term credit limit",
          "short term credit limit to farmers for cultivation expenses")
    ]),
]


@pytest.fixture()
def env(tmp_path, monkeypatch):
    data = tmp_path / "data"
    (data / "processed").mkdir(parents=True)
    (data / "graph").mkdir()

    rows = [
        {
            "chunk_id": cid,
            "doc_id": d,
            "page": p,
            "title": d,
            "language": "en",
            "extraction": "text",
            "text": t
        }
        for cid, (d, p, t) in CHUNKS.items()
    ]

    (data / "processed" / "chunks.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows),
        encoding="utf-8"
    )

    g = build_graph(RECS, load_aliases())

    (data / "graph" / "graph_approved.json").write_text(
        json.dumps(g),
        encoding="utf-8"
    )

    for k, v in {
        "DATA_DIR": str(data),
        "CHROMA_DIR": str(tmp_path / "chroma"),
        "EMBEDDING_BACKEND": "hash",
        "RERANKER_BACKEND": "none",
        "GRAPH_BACKEND": "json"
    }.items():
        monkeypatch.setenv(k, v)

    get_settings.cache_clear()
    embed._embedder = None
    pipeline._state.clear()
    GS.reset_cache()

    from retrieval.index import build_index
    build_index()

    yield data

    get_settings.cache_clear()
    embed._embedder = None
    pipeline._state.clear()
    GS.reset_cache()


# ---------------- entity linking / intent ----------------

def test_link_schemes_handles_spelling_variants_tamil_and_short_aliases(env):
    store = GS.get_store()

    assert GR.link_schemes(
        "What is the amount under PM-KISAN?", store
    ) == ["pm_kisan"]

    assert GR.link_schemes(
        "how much does pm kisan pay", store
    ) == ["pm_kisan"]

    assert GR.link_schemes(
        "pm kissan amount please", store
    ) == ["pm_kisan"]

    assert GR.link_schemes(
        "pmkisanxyz is not a scheme", store
    ) == []

    assert GR.link_schemes(
        "What is the weather today?", store
    ) == []

    g = build_graph(
        [
            rec(
                "pmk_p1",
                [
                    F(
                        "PM-KISAN",
                        "OFFERS",
                        "Annual amount Rs. 6,000",
                        "Annual amount Rs. 6,000"
                    )
                ]
            )
        ],
        load_aliases()
    )

    ta = GS.JsonStore(g)

    assert GR.link_schemes(
        "PM-KISAN scheme amount?", ta
    ) == ["pm_kisan"]


def test_relation_intent_detection():
    assert GR.detect_relations(
        "What documents are required?"
    ) == {"REQUIRES_DOC"}

    assert "REQUIRES_ELIGIBILITY" in GR.detect_relations(
        "யாருக்கு தகுதி உள்ளது"
    )

    assert "OFFERS" in GR.detect_relations(
        "How much subsidy do farmers get?"
    )

    assert GR.detect_relations("hello") == set()


# ---------------- store ----------------

def test_json_store_and_backend_selection(env, monkeypatch):
    # Verify JSON backend.
    st = GS.get_store()

    assert st.name == "json"
    assert "pm_kisan" in st.schemes()

    facts = st.facts(["pm_kisan"])

    assert {f["rel"] for f in facts} == {
        "OFFERS",
        "REQUIRES_DOC",
        "ADMINISTERED_BY"
    }

    assert facts[0]["chunk_id"].startswith("pmk")

    # Verify GRAPH_BACKEND=off.
    monkeypatch.setenv("GRAPH_BACKEND", "off")
    GS.reset_cache()

    assert GS.get_store() is None

    # Simulate Neo4j being unavailable.
    def neo4j_unavailable(*args, **kwargs):
        raise RuntimeError(
            "Neo4j intentionally unavailable in this test"
        )

    fake_neo4j = SimpleNamespace(
        GraphDatabase=SimpleNamespace(
            driver=neo4j_unavailable
        )
    )

    monkeypatch.setitem(
        sys.modules,
        "neo4j",
        fake_neo4j
    )

    # Verify auto mode falls back to approved JSON.
    monkeypatch.setenv("GRAPH_BACKEND", "auto")
    GS.reset_cache()

    fallback = GS.get_store()

    assert fallback is not None
    assert fallback.name == "json"
    assert "pm_kisan" in fallback.schemes()


def test_raw_graph_file_is_ignored(env):
    approved = env / "graph" / "graph_approved.json"
    approved.unlink()

    (env / "graph" / "graph.json").write_text(
        json.dumps(build_graph(RECS, load_aliases())),
        encoding="utf-8"
    )

    GS.reset_cache()

    assert GS.get_store() is None


def test_approved_graph_file_takes_precedence(env):
    (env / "graph" / "graph_approved.json").write_text(
        json.dumps(build_graph(RECS[:1], load_aliases())),
        encoding="utf-8"
    )

    GS.reset_cache()

    assert list(GS.get_store().schemes()) == ["pm_kisan"]


class FakeDriver:
    def __init__(self, tables):
        self.tables = tables

    def session(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def run(self, q, **p):
        class R:
            def __init__(s, d):
                s.d = d

            def data(s):
                return s.d

        key = "schemes" if "RETURN s.id AS id" in q else "facts"

        return [
            R(r)
            for r in self.tables[key]
        ]


def test_neo4j_store_parses_provenance():
    prov = json.dumps([
        {
            "doc_id": "pmk",
            "page": 2,
            "chunk_id": "pmk_p2",
            "evidence": "e"
        }
    ])

    st = GS.Neo4jStore(
        FakeDriver({
            "schemes": [
                {
                    "id": "pm_kisan",
                    "aliases": ["PM-KISAN"]
                }
            ],
            "facts": [
                {
                    "scheme": "pm_kisan",
                    "rel": "REQUIRES_DOC",
                    "object": "Aadhaar",
                    "prov": prov
                }
            ]
        })
    )

    assert st.schemes() == {
        "pm_kisan": ["PM-KISAN"]
    }

    assert st.facts(["pm_kisan"])[0]["chunk_id"] == "pmk_p2"


# ---------------- retrieval ----------------

def test_hybrid_graph_scopes_to_the_scheme_and_prefers_the_asked_relation(env):
    q = "What documents are required for PM-KISAN?"

    base = pipeline.retrieve(q, "hybrid", 3)

    assert any(
        h.chunk["doc_id"] == "go"
        for h in base
    )

    hits = pipeline.retrieve(q, "hybrid_graph", 3)

    assert all(
        h.chunk["doc_id"] == "pmk"
        for h in hits
    )

    assert hits[0].chunk["chunk_id"] == "pmk_p2"
    assert hits[0].ranks["route"] == "scoped"
    assert hits[0].ranks["schemes"] == ["pm_kisan"]


def test_falls_back_when_graph_cannot_help(env):
    q = "What is the weather today in the district?"

    fb = pipeline.retrieve(q, "hybrid_graph", 3)

    assert fb
    assert all(
        h.ranks["route"] == "fallback_no_scheme"
        for h in fb
    )

    assert [
        h.chunk["chunk_id"] for h in fb
    ] == [
        h.chunk["chunk_id"]
        for h in pipeline.retrieve(q, "hybrid_rerank", 3)
    ]

    assert pipeline.retrieve(q, "graph", 3) == []

    narrow = pipeline.retrieve(
        "Kisan Credit Card limit?",
        "hybrid_graph",
        3
    )

    assert narrow[0].ranks["route"] == "fallback_scope_too_narrow"


def test_graph_only_mode_returns_evidence_chunks_only(env):
    hits = pipeline.retrieve(
        "How much does PM-KISAN pay per year?",
        "graph",
        5
    )

    assert {
        h.chunk["chunk_id"] for h in hits
    } == {
        "pmk_p1",
        "pmk_p2",
        "pmk_p3"
    }

    assert hits[0].chunk["chunk_id"] == "pmk_p1"

    assert all(
        h.ranks["route"] == "graph"
        for h in hits
    )


def test_not_found_guard_uses_raw_rerank_score(env, monkeypatch):
    from generation import answer as ans

    monkeypatch.setenv(
        "RERANKER_BACKEND",
        "cross-encoder"
    )

    get_settings.cache_clear()

    hit = pipeline.Hit(
        pipeline._load()[0]["pmk_p1"],
        0.95,
        {
            "rerank_score": 0.01,
            "route": "scoped"
        }
    )

    hit.chunk = {
        "chunk_id": "x",
        "doc_id": "pmk",
        "page": 1,
        "title": "t",
        "language": "en",
        "extraction": "text",
        "text": "t"
    }

    monkeypatch.setattr(
        ans,
        "retrieve",
        lambda *a, **k: [hit]
    )

    monkeypatch.setattr(
        ans,
        "call_ollama",
        lambda m: pytest.fail("must not call the LLM")
    )

    assert ans.answer_question(
        "unrelated question here",
        mode="hybrid_graph"
    )["found"] is False


# ---------------- API ----------------

def test_link_endpoint(env):
    from api import graphrag_routes as R

    app = FastAPI()
    app.include_router(R.router)

    r = TestClient(app).get(
        "/graph/link",
        params={
            "q": "What documents are needed for PM-KISAN?"
        }
    ).json()

    assert r["backend"] == "json"
    assert r["schemes"] == ["pm_kisan"]
    assert r["relations_asked"] == ["REQUIRES_DOC"]

    assert {
        f["rel"] for f in r["facts"]
    } >= {"REQUIRES_DOC"}

    assert all(
        "evidence" in f
        for f in r["facts"]
    )

    assert TestClient(app).get(
        "/graph/link",
        params={"q": "nothing relevant"}
    ).json()["schemes"] == []


# ---------------- approval-gated graph ----------------

def _write_extractions(env):
    lines = []

    for r in RECS[:3]:
        lines.append(
            json.dumps({
                **r,
                "error": None,
                "key": r["chunk_id"],
                "dropped": []
            })
        )

    (env / "graph" / "extractions.jsonl").write_text(
        "\n".join(lines),
        encoding="utf-8"
    )


def test_approval_flow_loads_only_approved_facts(env, monkeypatch):
    _write_extractions(env)

    assert AP.export(10, only="pmk") == 3
    assert AP.export(10, only="pmk") == 0

    path = env / "graph" / "approval_review.csv"

    rows = list(
        csv.reader(path.open(encoding="utf-8"))
    )

    head = rows[0]

    flag = head.index("approve(1|0)")
    obj = head.index("object")
    rel = head.index("relation")

    for r in rows[1:]:
        r[flag] = (
            "0"
            if r[rel] == "ADMINISTERED_BY"
            else "1"
        )

        if r[rel] == "REQUIRES_DOC":
            r[obj] = "Aadhaar and land records"

    with path.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as f:
        csv.writer(f).writerows(rows)

    assert AP.report()["approved"] == 2
    assert AP.report()["reviewed"] == 3

    out = AP.apply()

    assert out["facts"] == 2
    assert out["not_verbatim_after_edit"] == 1

    g = json.loads(
        (env / "graph" / "graph_approved.json").read_text(
            encoding="utf-8"
        )
    )

    names = {
        n["name"]
        for n in g["nodes"]
        if n["label"] not in ("Scheme", "Chunk")
    }

    assert "Aadhaar and land records" in names
    assert len(names) == 2

    queries = []

    class S:
        def run(self, q, **p):
            queries.append(q)
            return []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class D(FakeDriver):
        def session(self):
            return S()

        def __enter__(self):
            return self

    monkeypatch.setattr(AP, "driver", lambda: D({}))
    monkeypatch.setattr(AP, "stats", lambda s: {})

    AP.load_to_neo4j()

    assert queries
    assert not any("DELETE" in q for q in queries)


def test_eval_report_shows_graph_routes(env):
    from eval import rag_eval as RE

    qs = [
        {
            "id": "q1",
            "question": "What documents are required for PM-KISAN?",
            "language": "en",
            "type": "single_hop",
            "gold": [
                {
                    "doc_id": "pmk",
                    "page": 2
                }
            ]
        },
        {
            "id": "q2",
            "question": "What is the weather today in the district?",
            "language": "en",
            "type": "single_hop",
            "gold": [
                {
                    "doc_id": "go",
                    "page": 1
                }
            ]
        }
    ]

    rows, scores = RE.run_retrieval(
        qs,
        ["hybrid_rerank", "hybrid_graph"],
        pipeline._load()[0]
    )

    routes = {
        (r["id"], r["mode"]): r["route"]
        for r in rows
    }

    assert routes[("q1", "hybrid_graph")] == "scoped"
    assert routes[("q2", "hybrid_graph")] == "fallback_no_scheme"

    assert (
        "Routes taken by hybrid_graph: fallback_no_scheme=1, scoped=1"
        in RE.retrieval_report(rows, scores)
    )
