"""Support routes for the web UI: speech-to-text (local Whisper), feedback logging, static UI hosting.

Whisper runs locally with faster-whisper (CPU, int8). Env: WHISPER_MODEL (default `small`; `medium` is noticeably
better for Tamil but slower and needs ~1.5 GB RAM), WHISPER_DEVICE (cpu|cuda), WHISPER_COMPUTE (int8), WHISPER_DIR.
"""
import json
import os
import tempfile
import threading
import time
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import get_settings

router = APIRouter(tags=["ui"])
MAX_AUDIO_BYTES = 25 * 1024 * 1024
HINT = "PM-KISAN, PMFBY, Kisan Credit Card, பிஎம் கிசான், பயிர் காப்பீடு, மானியம்"  # biases Whisper towards domain words
_lock = threading.Lock()
_whisper = None


def _get_whisper():
    global _whisper
    with _lock:
        if _whisper is None:
            from faster_whisper import WhisperModel  # heavy import, keep lazy

            _whisper = WhisperModel(os.environ.get("WHISPER_MODEL", "small"),
                                    device=os.environ.get("WHISPER_DEVICE", "cpu"),
                                    compute_type=os.environ.get("WHISPER_COMPUTE", "int8"),
                                    download_root=os.environ.get("WHISPER_DIR") or None)
        return _whisper


def _transcribe_file(path: str, language: str | None) -> dict:
    segments, info = _get_whisper().transcribe(path, language=language, beam_size=1, vad_filter=True, initial_prompt=HINT)
    text = " ".join(s.text.strip() for s in segments).strip()
    return {"text": text, "language": info.language, "duration": round(info.duration, 1)}


@router.post("/transcribe")
async def transcribe(file: UploadFile = File(...), language: str | None = Form(None)):
    if language not in (None, "", "ta", "en"):
        raise HTTPException(422, "language must be 'ta' or 'en' (or omitted for auto-detect)")
    data = await file.read()
    if not data:
        raise HTTPException(400, "empty audio")
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(413, "audio too large (max 25 MB)")
    suffix = ".ogg" if "ogg" in (file.content_type or "") else ".webm" if "webm" in (file.content_type or "") else ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        path = tmp.name
    try:
        return await run_in_threadpool(_transcribe_file, path, language or None)
    except ImportError:
        raise HTTPException(503, "faster-whisper is not installed (add it to requirements.txt and rebuild)")
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"transcription failed: {str(e)[:200]}")
    finally:
        Path(path).unlink(missing_ok=True)


class Feedback(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    answer: str = Field("", max_length=8000)
    rating: int
    mode: str = ""
    comment: str = Field("", max_length=1000)
    citations: list[dict] = []


@router.post("/feedback")
def feedback(fb: Feedback):
    """Thumbs up/down from the UI, appended to data/feedback/feedback.jsonl (useful as extra evaluation data)."""
    if fb.rating not in (-1, 1):
        raise HTTPException(422, "rating must be 1 (helpful) or -1 (not helpful)")
    path = Path(get_settings().data_dir) / "feedback" / "feedback.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **fb.model_dump()}, ensure_ascii=False) + "\n")
    return {"ok": True}


def mount_ui(app, dist: Path | None = None) -> bool:
    """Serve the built React app at /app/ (same origin as the API, so no CORS)."""
    dist = dist or Path("frontend/dist")
    if not (dist / "index.html").exists():
        return False
    app.mount("/app", StaticFiles(directory=str(dist), html=True), name="ui")
    return True
