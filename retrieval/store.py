"""Chunk store: loads data/processed/chunks.jsonl once."""
import json
from pathlib import Path

from config import get_settings


def chunks_path() -> Path:
    return Path(get_settings().data_dir) / "processed" / "chunks.jsonl"


def load_chunks(path: Path | None = None) -> dict[str, dict]:
    path = path or chunks_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m ingestion.run` first.")
    out: dict[str, dict] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                c = json.loads(line)
                out[c["chunk_id"]] = c
    return out
