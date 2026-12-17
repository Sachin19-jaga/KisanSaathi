
"""Question -> retrieval -> grounded answer with citations."""

import re
import time

import httpx

from config import get_settings
from generation.attribution import repair_citations
from eval.rag_metrics import number_grounding
from generation.prompt import (
    CITE_REMINDER,
    NOT_FOUND,
    OCR_NOTE,
    VERIFY_NOTE,
    build_messages,
    detect_language,
)
from retrieval.pipeline import retrieve

_CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


class LLMUnavailable(RuntimeError):
    pass


def call_ollama(messages: list[dict]) -> str:
    s = get_settings()

    try:
        response = httpx.post(
            f"{s.ollama_base_url}/api/chat",
            json={
                "model": s.answer_model,
                "messages": messages,
                "stream": False,
                "keep_alive": s.llm_keep_alive,
                "options": {
                    "temperature": s.llm_temperature,
                    "num_ctx": s.llm_num_ctx,
                    "num_predict": s.llm_num_predict,
                },
            },
            timeout=s.llm_timeout,
        )

        response.raise_for_status()

        return response.json()["message"]["content"].strip()

    except (httpx.HTTPError, KeyError) as error:
        raise LLMUnavailable(
            f"Ollama call failed ({s.ollama_base_url}, "
            f"model {s.answer_model}): {error}"
        ) from error


def cited_numbers(text: str, n_hits: int) -> list[int]:
    seen = []

    for match in _CITE.finditer(text):
        for value in match.group(1).split(","):
            number = int(value)

            if 1 <= number <= n_hits and number not in seen:
                seen.append(number)

    return seen


def _cite(number: int, hit) -> dict:
    chunk = hit.chunk

    return {
        "n": number,
        "doc_id": chunk["doc_id"],
        "title": chunk["title"],
        "page": chunk["page"],
        "extraction": chunk["extraction"],
        "needs_review": bool(chunk.get("needs_review")),
        "snippet": chunk["text"][:300],
    }


def answer_question(
    question: str,
    mode: str = "hybrid_rerank",
    k: int | None = None,
) -> dict:

    settings = get_settings()
    language = detect_language(question)

    start = time.time()

    hits = retrieve(question, mode, k)

    retrieval_time = time.time() - start

    base = {
        "question": question,
        "language": language,
        "mode": mode,
        "timing": {
            "retrieval_s": round(retrieval_time, 2)
        },
    }

    # Check whether retrieval produced sufficiently relevant results.
    weak = (
        not hits
        or (
            mode in ("hybrid_rerank", "hybrid_graph")
            and settings.reranker_backend != "none"
            and hits[0].ranks.get("rerank_score", hits[0].score) < settings.rerank_min_score
        )
    )

    if weak:
        return {
            **base,
            "answer": NOT_FOUND[language],
            "found": False,
            "citations": [],
            "citation_ok": False,
            "citation_retry": False,
            "sources": [
                _cite(i, hit)
                for i, hit in enumerate(hits, 1)
            ],
            "notes": [VERIFY_NOTE[language]],
        }

    generation_start = time.time()

    # Passages are already ordered by retrieval relevance.
    messages = build_messages(question, hits, language)

    text = call_ollama(messages)

    used = cited_numbers(text, len(hits))

    citation_retry = False

    # Retry once if the model omitted valid citations.
    if not used:
        citation_retry = True

        retry_messages = messages + [
            {
                "role": "assistant",
                "content": text,
            },
            {
                "role": "user",
                "content": CITE_REMINDER[language],
            },
        ]

        retry_text = call_ollama(retry_messages)

        retry_used = cited_numbers(
            retry_text,
            len(hits),
        )

        if retry_used:
            text = retry_text
            used = retry_used

    # Preserve the original model response for debugging.
    answer_raw = text
    attribution = []

    # Repair citations and verify sentence-level support.
    if settings.attribution_enabled:
        text, used, attribution = repair_citations(
            text,
            hits,
            question=question,
        )

        # SAFETY CHECK 1:
        # Refuse the answer if any sentence is unsupported.
        unsupported = any(
            item.get("unsupported", False)
            for item in attribution
        )

        if unsupported:
            return {
                **base,
                "answer": NOT_FOUND[language],
                "found": False,
                "answer_raw": answer_raw,
                "attribution": attribution,
                "citation_ok": False,
                "citation_retry": citation_retry,
                "citations": [],
                "sources": [
                    _cite(i, hit)
                    for i, hit in enumerate(hits, 1)
                ],
                "notes": [VERIFY_NOTE[language]],
                "timing": {
                    **base["timing"],
                    "generation_s": round(
                        time.time() - generation_start,
                        2,
                    ),
                },
            }

    # SAFETY CHECK 2:
    # Verify numerical figures using cited passages only.
    # If no valid citation exists, fall back to all retrieved passages.
    if used:
        grounding_hits = [
            hits[number - 1]
            for number in used
            if 1 <= number <= len(hits)
        ]
    else:
        grounding_hits = hits

    retrieved_context = "\n".join(
        hit.chunk["text"]
        for hit in grounding_hits
    )

    grounding = number_grounding(
        text,
        retrieved_context,
    )

    if grounding["ungrounded"]:
        return {
            **base,
            "answer": NOT_FOUND[language],
            "found": False,
            "answer_raw": answer_raw,
            "attribution": attribution,
            "number_grounding": grounding,
            "citation_ok": False,
            "citation_retry": citation_retry,
            "citations": [],
            "sources": [
                _cite(i, hit)
                for i, hit in enumerate(hits, 1)
            ],
            "notes": [VERIFY_NOTE[language]],
            "timing": {
                **base["timing"],
                "generation_s": round(
                    time.time() - generation_start,
                    2,
                ),
            },
        }

    notes = [VERIFY_NOTE[language]]

    # Add OCR warning if a cited passage came from OCR.
    if any(
        hits[number - 1].chunk.get("extraction") == "ocr"
        for number in (
            used or range(1, len(hits) + 1)
        )
    ):
        notes.insert(0, OCR_NOTE[language])

    return {
        **base,
        "answer": text,
        "found": True,
        "answer_raw": answer_raw,
        "attribution": attribution,
        "number_grounding": grounding,
        "citation_ok": bool(used),
        "citation_retry": citation_retry,
        "citations": [
            _cite(number, hits[number - 1])
            for number in used
        ],
        "sources": [
            _cite(i, hit)
            for i, hit in enumerate(hits, 1)
        ],
        "notes": notes,
        "timing": {
            **base["timing"],
            "generation_s": round(
                time.time() - generation_start,
                2,
            ),
        },
    }
