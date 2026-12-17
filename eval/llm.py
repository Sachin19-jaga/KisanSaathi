"""Tiny Ollama client for evaluation tooling (question drafting, optional LLM judge)."""
import httpx

from config import get_settings


def chat(messages: list[dict], json_mode: bool = False, model: str | None = None) -> str:
    s = get_settings()
    body = {"model": model or s.answer_model, "messages": messages, "stream": False, "keep_alive": "30m",
            "options": {"temperature": 0.2, "num_ctx": s.llm_num_ctx}}
    if json_mode:
        body["format"] = "json"
    r = httpx.post(f"{s.ollama_base_url}/api/chat", json=body, timeout=s.llm_timeout)
    r.raise_for_status()
    return r.json()["message"]["content"].strip()
