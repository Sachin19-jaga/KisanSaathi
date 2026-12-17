"""Idempotent patch: wires attribution repair into /ask and adds before/after citation metrics to the evaluation.

    python scripts/apply_phase3b_patch.py && docker compose restart api
"""
from pathlib import Path

todo: list[str] = []


def rw(path, fn):
    p = Path(path)
    if not p.exists():
        todo.append(f"{path} not found")
        return
    old = p.read_text(encoding="utf-8")
    new = fn(old)
    print(("patched  " if new != old else "ok       ") + path)
    if new != old:
        p.write_text(new, encoding="utf-8")


def sub(t, old, new, what):
    if old not in t:
        todo.append(f"{what}: expected code not found, apply by hand")
        return t
    return t.replace(old, new, 1)


def patch_config(t):
    if "attribution_enabled" in t:
        return t
    block = ('    attribution_enabled: bool = True  # re-attribute citations to the passage that supports each sentence\n'
             '    attribution_method: str = "hybrid"  # lexical | embedding | hybrid\n'
             '    attribution_keep_ratio: float = 0.9  # keep the model\'s own citation if it supports nearly as well as the best\n'
             '    attribution_weak_lex: float = 0.15  # below both thresholds a sentence counts as unsupported\n'
             '    attribution_weak_emb: float = 0.45\n')
    for marker in ('    llm_keep_alive: str = "30m"', "    llm_num_predict: int = 450", "    llm_timeout: int = 240"):
        for line in t.splitlines(keepends=True):
            if line.startswith(marker):
                return t.replace(line, line + block, 1)
    todo.append("config.py: add the attribution_* settings by hand (see this script)")
    return t


def patch_answer(t):
    if "repair_citations" in t:
        return t
    t = sub(t, "from generation.prompt import", "from generation.attribution import repair_citations\nfrom generation.prompt import", "answer.py import")
    t = sub(t, "    notes = [VERIFY_NOTE[lang]]\n",
            "    answer_raw, attribution = text, []\n"
            "    if s.attribution_enabled:  # make citations point at the passages that really support each sentence\n"
            "        text, used, attribution = repair_citations(text, hits)\n"
            "    notes = [VERIFY_NOTE[lang]]\n", "answer.py repair step")
    return sub(t, '"found": True,', '"found": True, "answer_raw": answer_raw, "attribution": attribution,', "answer.py response")


def patch_eval(t):
    if "raw_cite_hit" in t:
        return t
    t = sub(t, "                row.update(M.citation_metrics(r[\"citations\"], gold))\n",
            "                row.update(M.citation_metrics(r[\"citations\"], gold))\n"
            "                if r.get(\"answer_raw\") is not None:  # citations as the model wrote them, before repair\n"
            "                    raw_idx = ans.cited_numbers(r[\"answer_raw\"], len(r[\"sources\"]))\n"
            "                    raw = M.citation_metrics([r[\"sources\"][i - 1] for i in raw_idx], gold)\n"
            "                    row.update({f\"raw_{k}\": v for k, v in raw.items()})\n", "rag_eval run_answers")
    t = sub(t, '"has_citation", "cite_precision", "cite_hit",',
            '"raw_has_citation", "raw_cite_precision", "raw_cite_hit", "has_citation", "cite_precision", "cite_hit",',
            "rag_eval report columns")
    return t


rw("config.py", patch_config)
rw("generation/answer.py", patch_answer)
rw("eval/rag_eval.py", patch_eval)
print("\nManual steps needed:\n - " + "\n - ".join(todo) if todo else "\nAll patches applied.")
