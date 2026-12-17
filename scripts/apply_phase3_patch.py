"""Idempotent Phase 3 patch for an EXISTING project (does not overwrite your files).

    python scripts/apply_phase3_patch.py

1. Missing citations: asks the model to cite at the end of the prompt, and retries once when an answer has no
   [n] marker (small models forget). Adds `citation_ok` / `citation_retry` to the /ask response.
2. Slow Tamil answers: caps output length (num_predict) and keeps the model loaded (keep_alive), which removes
   the multi-second reload before every first answer.
3. Makefile targets for the evaluation tools.
"""
from pathlib import Path

todo: list[str] = []


def rw(path: str, fn) -> None:
    p = Path(path)
    if not p.exists():
        todo.append(f"{path} not found")
        return
    old = p.read_text(encoding="utf-8")
    new = fn(old)
    print(("patched  " if new != old else "ok       ") + path)
    if new != old:
        p.write_text(new, encoding="utf-8")


def sub(t: str, old: str, new: str, what: str) -> str:
    if old not in t:
        todo.append(f"{what}: could not find the expected code, apply by hand")
        return t
    return t.replace(old, new, 1)


def patch_config(t: str) -> str:
    if "llm_num_predict" in t:
        return t
    return sub(t, "    llm_timeout: int = 240\n",
               "    llm_timeout: int = 240\n    llm_num_predict: int = 450  # cap answer length (faster, no rambling)\n"
               '    llm_keep_alive: str = "30m"  # keep the model in memory between questions\n', "config.py")


def patch_prompt(t: str) -> str:
    if "CITE_REMINDER" in t:
        return t
    t = sub(t, "\n\ndef detect_language",
            '\nCITE_REMINDER = {\n'
            '    "en": "Your answer has no citations. Rewrite it using only the passages and cite every fact like [1] or [2][3].",\n'
            '    "ta": "உங்கள் பதிலில் மேற்கோள் எண்கள் இல்லை. பத்திகளை மட்டும் பயன்படுத்தி, ஒவ்வொரு தகவலுக்கும் [1] அல்லது [2][3] போல மேற்கோள் எண்ணைச் சேர்த்து மீண்டும் எழுதவும்."\n'
            "}\n\n\ndef detect_language", "prompt.py")
    return sub(t, 'f"Context passages:\\n\\n{build_context(hits)}\\n\\nQuestion: {question}"',
               'f"Context passages:\\n\\n{build_context(hits)}\\n\\nQuestion: {question}\\n\\n(Answer only from the passages and cite them like [1].)"',
               "prompt.py user message")


def patch_answer(t: str) -> str:
    if "citation_retry" in t:
        return t
    t = sub(t, "from generation.prompt import NOT_FOUND, OCR_NOTE, VERIFY_NOTE, build_messages, detect_language",
            "from generation.prompt import CITE_REMINDER, NOT_FOUND, OCR_NOTE, VERIFY_NOTE, build_messages, detect_language",
            "answer.py import")
    t = sub(t, '"options": {"temperature": s.llm_temperature, "num_ctx": s.llm_num_ctx}},',
            '"keep_alive": s.llm_keep_alive,\n                  "options": {"temperature": s.llm_temperature, "num_ctx": s.llm_num_ctx,\n'
            '                              "num_predict": s.llm_num_predict}},', "answer.py ollama options")
    t = sub(t, "    text = call_ollama(build_messages(question, hits, lang))\n    used = cited_numbers(text, len(hits))\n",
            "    messages = build_messages(question, hits, lang)\n    text = call_ollama(messages)\n"
            "    used = cited_numbers(text, len(hits))\n    citation_retry = False\n"
            "    if not used:  # small models often forget citations: ask once more, keep the retry only if it cites\n"
            "        citation_retry = True\n"
            '        retry = call_ollama(messages + [{"role": "assistant", "content": text},\n'
            '                                        {"role": "user", "content": CITE_REMINDER[lang]}])\n'
            "        if cited_numbers(retry, len(hits)):\n"
            "            text, used = retry, cited_numbers(retry, len(hits))\n", "answer.py citation retry")
    return sub(t, '    return {**base, "answer": text, "found": True,',
               '    return {**base, "answer": text, "found": True, "citation_ok": bool(used), "citation_retry": citation_retry,',
               "answer.py response fields")


MAKE = (
    "\n# ---- Phase 3: evaluation ----\n"
    "q-draft:\n\tdocker compose exec api python -m eval.rag_questions draft --n 40\n\n"
    "q-draft-cross:\n\tdocker compose exec api python -m eval.rag_questions draft --n 10 --cross\n\n"
    "q-review:\n\tdocker compose exec api python -m eval.rag_questions review\n\n"
    "q-add:\n\tdocker compose exec api python -m eval.rag_questions add\n\n"
    "q-validate:\n\tdocker compose exec api python -m eval.rag_questions validate\n\n"
    "rag-eval:\n\tdocker compose exec api python -m eval.rag_eval retrieval\n\n"
    "rag-answers:\n\tdocker compose exec api python -m eval.rag_eval answers --export-review 30\n\n"
    "rag-report:\n\tdocker compose exec api python -m eval.rag_eval report\n"
)

rw("config.py", patch_config)
rw("generation/prompt.py", patch_prompt)
rw("generation/answer.py", patch_answer)
rw("Makefile", lambda t: t if "rag_questions" in t else t.rstrip("\n") + "\n" + MAKE)
print("\nManual steps needed:\n - " + "\n - ".join(todo) if todo else "\nAll patches applied.")
