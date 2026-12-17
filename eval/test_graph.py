import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from config import get_settings
from graph import extract as X
from graph import grounding as G
from graph import load_neo4j as L
from graph import resolve as R
from graph import review as V
from graph.schema import LABELS

EN = ("Under PM-KISAN, an income support of Rs 6,000 per year is given to eligible farmer families in three "
      "equal instalments of Rs 2,000 each. Applicants must submit Aadhaar and land records to the village officer.")
TA = "பிஎம் கிசான் திட்டத்தின் கீழ் தகுதியுள்ள விவசாயக் குடும்பங்களுக்கு ஆண்டுக்கு ரூ. 6,000 வழங்கப்படும்."


def fact(**kw):
    base = {"scheme": "PM-KISAN", "relation": "OFFERS", "object": "income support of Rs 6,000 per year",
            "evidence": "an income support of Rs 6,000 per year is given to eligible farmer families"}
    return {**base, **kw}


# ---------------- grounding ----------------
def test_grounding_accepts_supported_fact():
    assert G.verify_fact(fact(), EN, None) == (True, "ok")


def test_grounding_rejects_hallucinations():
    assert G.verify_fact(fact(object="income support of Rs 8,000 per year"), EN, None)[1] == "object_not_in_passage"
    assert G.verify_fact(fact(evidence="farmers receive a free tractor every year"), EN, None)[1] == "evidence_not_in_passage"
    assert G.verify_fact(fact(scheme="PMFBY"), EN, None)[1] == "scheme_not_in_passage"


def test_default_scheme_is_accepted_when_passage_does_not_name_it():
    text = "An income support of Rs 6,000 per year is given to eligible farmer families in three instalments."
    f = fact(evidence="An income support of Rs 6,000 per year is given to eligible farmer families")
    assert G.verify_fact(f, text, None)[1] == "scheme_not_in_passage"
    assert G.verify_fact(f, text, "PM-KISAN") == (True, "ok")


def test_grounding_handles_tamil_digits_commas_and_joiners():
    assert G.norm("ரூ. ௬,௦௦௦ க்\u200c") == "ரூ. 6000 க்"
    f = {"scheme": "பிஎம் கிசான்", "relation": "OFFERS", "object": "ஆண்டுக்கு ரூ. 6,000",
         "evidence": "தகுதியுள்ள விவசாயக் குடும்பங்களுக்கு ஆண்டுக்கு ரூ. 6,000 வழங்கப்படும்"}
    assert G.verify_fact(f, TA, None) == (True, "ok")


# ---------------- extraction ----------------
def test_parse_facts_filters_bad_relations_and_garbage():
    raw = '```json\n{"facts": [{"scheme":"A","relation":"OFFERS","object":"x","evidence":"y"},' \
          '{"scheme":"A","relation":"MADE_UP","object":"x","evidence":"y"}]}\n```'
    assert [f["relation"] for f in X.parse_facts(raw)] == ["OFFERS"]
    assert X.parse_facts("sorry, no JSON") == [] and X.parse_facts('{"facts": "nope"}') == []


def test_relevance_filter():
    assert X.relevant({"text": EN}) and not X.relevant({"text": "Page intentionally left blank. " * 3})
    assert not X.relevant({"text": "short scheme"})


def test_extract_chunk_keeps_grounded_drops_invented_and_fills_default():
    llm_out = json.dumps({"facts": [
        fact(),
        fact(relation="OFFERS", object="Rs 9,000 bonus", evidence="an income support of Rs 6,000 per year is given"),
        fact(scheme="", relation="REQUIRES_DOC", object="Aadhaar and land records",
             evidence="must submit Aadhaar and land records to the village officer"),
    ]})
    rec = X.extract_chunk({"chunk_id": "c1", "doc_id": "pmk", "page": 2, "language": "en", "extraction": "text", "text": EN},
                          "m", "PM-KISAN", llm=lambda p, m: llm_out)
    assert len(rec["facts"]) == 2 and rec["dropped"][0]["reason"] == "object_not_in_passage"
    assert rec["facts"][1]["scheme"] == "PM-KISAN"


def test_extract_chunk_records_llm_errors_instead_of_crashing():
    def boom(p, m):
        raise RuntimeError("ollama down")

    rec = X.extract_chunk({"chunk_id": "c1", "doc_id": "d", "page": 1, "language": "en", "extraction": "text", "text": EN}, "m", llm=boom)
    assert rec["error"] and rec["facts"] == []


@pytest.fixture()
def env(tmp_path, monkeypatch):
    data = tmp_path / "data"
    (data / "processed").mkdir(parents=True)
    rows = [{"chunk_id": f"c{i}", "doc_id": "pmk", "page": i, "language": "en", "extraction": "text", "title": "PMK",
             "text": EN + f" Page {i}."} for i in range(1, 4)]
    (data / "processed" / "chunks.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    monkeypatch.setenv("DATA_DIR", str(data))
    get_settings.cache_clear()
    yield data
    get_settings.cache_clear()


def test_run_is_resumable(env):
    calls = []

    def llm(prompt, model):
        calls.append(1)
        return json.dumps({"facts": [fact()]})

    assert X.run("m", 1, "", llm=llm)["chunks_done"] == 1 and len(calls) == 1
    assert X.run("m", None, "", llm=llm)["chunks_done"] == 3 and len(calls) == 3  # only the 2 remaining were processed
    assert X.run("m", None, "", llm=llm)["chunks_done"] == 3 and len(calls) == 3  # nothing left to do
    assert (env / "graph" / "doc_schemes.json").exists()


# ---------------- resolution ----------------
def rec(cid, facts, page=1, doc="pmk"):
    return {"chunk_id": cid, "doc_id": doc, "page": page, "model": "m", "extraction": "text", "language": "en", "facts": facts}


def test_aliases_merge_english_and_tamil_names_of_the_same_scheme():
    g = R.build_graph([rec("c1", [fact(scheme="Pradhan Mantri Kisan Samman Nidhi")]),
                       rec("c2", [fact(scheme="பிஎம் கிசான்", object="ஆண்டுக்கு ரூ. 6,000")], page=2),
                       rec("c3", [fact(scheme="PM KISAN")], page=3)], R.load_aliases())
    schemes = [n for n in g["nodes"] if n["label"] == "Scheme"]
    assert len(schemes) == 1 and schemes[0]["id"] == "pm_kisan" and schemes[0]["name_ta"] and schemes[0]["name_en"]


def test_fuzzy_merge_is_per_language_and_edges_keep_all_provenance():
    g = R.build_graph([rec("c1", [fact(object="income support of Rs 6,000 per year")]),
                       rec("c2", [fact(object="Income support of Rs. 6,000 per year")], page=2),
                       rec("c3", [fact(object="ஆண்டுக்கு ரூ. 6,000")], page=3)], R.load_aliases())
    benefits = [n for n in g["nodes"] if n["label"] == "Benefit"]
    assert len(benefits) == 2  # two English phrasings merged, Tamil one kept separate
    offers = [e for e in g["edges"] if e["rel"] == "OFFERS"]
    merged = max(offers, key=lambda e: len(e["prov"]))
    assert {p["page"] for p in merged["prov"]} == {1, 2}


def test_amount_parsing():
    assert R.parse_amounts("income support of Rs 6,000 per year") == [6000.0]
    assert R.parse_amounts("subsidy of Rs. 1.20 lakh and Rs 50,000") == [120000.0, 50000.0]
    assert R.parse_amounts("ஒவ்வொரு தவணைக்கும் ரூ. 2,000") == [2000.0]


def test_graph_has_chunk_links_and_stats():
    g = R.build_graph([rec("c1", [fact(), fact(relation="REQUIRES_DOC", object="Aadhaar and land records",
                                               evidence="submit Aadhaar and land records")])], R.load_aliases())
    st = R.graph_stats(g)
    assert st["nodes"] == {"Scheme": 1, "Benefit": 1, "RequiredDocument": 1, "Chunk": 1}
    assert st["edges"]["OFFERS"] == 1 and st["edges"]["REQUIRES_DOC"] == 1 and st["edges"]["EVIDENCED_BY"] == 2
    assert st["edges"]["MENTIONED_IN"] == 1


# ---------------- Neo4j loading (fake session) ----------------
class FakeSession:
    def __init__(self):
        self.calls = []

    def run(self, q, **params):
        self.calls.append((" ".join(q.split()), params))


def _flat_ok(v):
    return isinstance(v, (str, int, float, bool)) or (isinstance(v, list) and all(isinstance(x, (str, int, float, bool)) for x in v))


def test_loader_builds_constraints_merges_and_only_uses_storable_properties():
    g = R.build_graph([rec("c1", [fact()])], R.load_aliases())
    s = FakeSession()
    L.load(g, s, reset=True)
    qs = [q for q, _ in s.calls]
    assert qs[0].startswith("MATCH (n) WHERE any(l IN labels(n)") and s.calls[0][1]["labels"] == LABELS
    assert sum(q.startswith("CREATE CONSTRAINT") for q in qs) == len(LABELS)
    assert any("MERGE (n:Scheme {id: r.id})" in q for q in qs)
    assert any("MATCH (a:Scheme {id: r.src}) MATCH (b:Benefit {id: r.dst}) MERGE (a)-[e:OFFERS]->(b)" in q for q in qs)
    for q, params in s.calls:
        for row in params.get("rows", []):
            assert all(_flat_ok(v) for v in row["props"].values()), row


# ---------------- review ----------------
def test_wilson_interval():
    lo, hi = V.wilson(8, 10)
    assert 0.45 < lo < 0.5 and 0.9 < hi < 0.98 and V.wilson(0, 0) == (0.0, 0.0)


def test_review_export_and_report(env):
    (env / "graph").mkdir()
    r = rec("c1", [fact(), fact(object="Rs 6,000 per year")])
    r.update({"error": None, "key": "k"})
    (env / "graph" / "extractions.jsonl").write_text(json.dumps(r), encoding="utf-8")
    path = V.export(10)
    import csv

    rows = list(csv.reader(path.open(encoding="utf-8")))
    assert len(rows) == 3 and rows[0][-2] == "correct(1|0)"
    rows[1][-2], rows[2][-2] = "1", "0"
    with path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)
    out = V.report(path)
    assert out["all"]["n"] == 2 and out["all"]["precision"] == 0.5 and "relation=OFFERS" in out


# ---------------- API ----------------
class FakeDriver:
    def __init__(self, rows):
        self.rows = rows

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def session(self):
        return self

    def run(self, q, **p):
        class R:
            def __init__(s, d):
                s.d = d

            def data(s):
                return s.d
        return [R(r) for r in self.rows]


def test_scheme_endpoint_groups_facts_and_404s(monkeypatch):
    from api import graph_routes as GR

    app = FastAPI()
    app.include_router(GR.router)
    rows = [{"id": "pm_kisan", "aliases": ["PM-KISAN"], "rel": "OFFERS", "object": "Rs 6,000 per year", "amounts": [6000.0],
             "evidence": "e", "pages": [2], "docs": ["pmk"]},
            {"id": "pm_kisan", "aliases": ["PM-KISAN"], "rel": "REQUIRES_DOC", "object": "Aadhaar", "amounts": None,
             "evidence": "e2", "pages": [3], "docs": ["pmk"]}]
    monkeypatch.setattr(GR, "driver", lambda: FakeDriver(rows))
    r = TestClient(app).get("/graph/scheme", params={"name": "kisan"})
    assert r.status_code == 200 and len(r.json()) == 1 and len(r.json()[0]["facts"]) == 2
    monkeypatch.setattr(GR, "driver", lambda: FakeDriver([]))
    assert TestClient(app).get("/graph/scheme", params={"name": "nothing"}).status_code == 404
