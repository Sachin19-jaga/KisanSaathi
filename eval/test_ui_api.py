import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import ui_routes as U
from config import get_settings


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    app = FastAPI()
    app.include_router(U.router)
    yield TestClient(app), tmp_path, app
    get_settings.cache_clear()


def test_transcribe_returns_text_and_passes_language(client, monkeypatch):
    c, _, _ = client
    seen = {}

    def fake(path, language):
        seen["language"] = language
        seen["exists"] = __import__("os").path.exists(path)
        return {"text": "பிஎம் கிசான் தொகை எவ்வளவு", "language": "ta", "duration": 2.5}

    monkeypatch.setattr(U, "_transcribe_file", fake)
    r = c.post("/transcribe", files={"file": ("speech.webm", b"\x1aE\xdf\xa3audio", "audio/webm")}, data={"language": "ta"})
    assert r.status_code == 200 and r.json()["text"].startswith("பிஎம்") and seen == {"language": "ta", "exists": True}
    r = c.post("/transcribe", files={"file": ("s.webm", b"data", "audio/webm")})  # auto-detect
    assert r.status_code == 200 and seen["language"] is None


def test_transcribe_validation_and_cleanup(client, monkeypatch):
    c, _, _ = client
    assert c.post("/transcribe", files={"file": ("s.webm", b"", "audio/webm")}).status_code == 400
    assert c.post("/transcribe", files={"file": ("s.webm", b"x", "audio/webm")}, data={"language": "fr"}).status_code == 422
    monkeypatch.setattr(U, "MAX_AUDIO_BYTES", 10)
    assert c.post("/transcribe", files={"file": ("s.webm", b"x" * 11, "audio/webm")}).status_code == 413
    monkeypatch.setattr(U, "MAX_AUDIO_BYTES", 1000)
    paths = []

    def boom(path, language):
        paths.append(path)
        raise RuntimeError("model exploded")

    monkeypatch.setattr(U, "_transcribe_file", boom)
    assert c.post("/transcribe", files={"file": ("s.webm", b"x", "audio/webm")}).status_code == 500
    assert not __import__("os").path.exists(paths[0])  # temp file is removed even on failure


def test_missing_whisper_package_gives_clear_503(client, monkeypatch):
    c, _, _ = client

    def no_pkg(path, language):
        raise ImportError("faster_whisper")

    monkeypatch.setattr(U, "_transcribe_file", no_pkg)
    r = c.post("/transcribe", files={"file": ("s.webm", b"x", "audio/webm")})
    assert r.status_code == 503 and "faster-whisper" in r.json()["detail"]


def test_feedback_is_appended_as_jsonl(client):
    c, tmp, _ = client
    body = {"question": "How much does PM-KISAN pay?", "answer": "Rs 6,000 [1]", "rating": 1, "mode": "hybrid_graph",
            "citations": [{"doc_id": "pmk", "page": 2}]}
    assert c.post("/feedback", json=body).json() == {"ok": True}
    assert c.post("/feedback", json={**body, "rating": -1, "comment": "wrong page"}).status_code == 200
    assert c.post("/feedback", json={**body, "rating": 0}).status_code == 422
    rows = [json.loads(l) for l in (tmp / "feedback" / "feedback.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["rating"] for r in rows] == [1, -1] and rows[1]["comment"] == "wrong page" and "ts" in rows[0]


def test_mount_ui_serves_index_only_when_built(client, tmp_path):
    _, _, app = client
    assert U.mount_ui(app, tmp_path / "missing") is False
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html><body>KisanSaathi UI</body></html>", encoding="utf-8")
    assert U.mount_ui(app, dist) is True
    assert "KisanSaathi UI" in TestClient(app).get("/app/").text
