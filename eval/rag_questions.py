"""Build and validate the RAG evaluation question set.

    python -m eval.rag_questions draft --n 40 --lang auto     # LLM drafts questions from your chunks
    python -m eval.rag_questions review                       # accept / edit / reject drafts in the terminal
    python -m eval.rag_questions add                          # write multi-hop / unanswerable questions yourself
    python -m eval.rag_questions validate                     # check gold pages exist, show counts vs targets

Question format (eval/rag_gt/questions.jsonl, one JSON per line):
  {"id","question","language":"en|ta","type":"single_hop|multi_hop|unanswerable",
   "gold":[{"doc_id","page"}], "gold_answer", "answer_keywords":[...], "notes"}
Gold is labelled by (doc_id, page), not chunk id, so it survives re-chunking and OCR changes.
"""
import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from ingestion.lang import tamil_ratio

GT_DIR = Path("eval/rag_gt")
Q_FILE, DRAFT_FILE = GT_DIR / "questions.jsonl", GT_DIR / "questions_draft.jsonl"
TYPES = ("single_hop", "multi_hop", "unanswerable")
TARGETS = {"single_hop": 40, "multi_hop": 25, "unanswerable": 5}
TARGET_XLING = 10

DRAFT_PROMPT = """You are helping build a test set for an assistant that answers farmers' questions about government agriculture schemes.
Read the passage and write ONE realistic question a farmer might ask whose answer is clearly stated in the passage.
Rules:
- Paraphrase: do not copy long phrases from the passage. Never say "the passage" or "the document".
- The question must make sense on its own (name the scheme or order if needed).
- Write the question and the answer in {language}. Answer: at most 25 words.
- keywords: 1-3 short items (numbers, names, amounts) copied EXACTLY as written in the passage and needed for a correct answer.
Return JSON only: {{"question": "...", "answer": "...", "keywords": ["..."]}}

Passage (from "{title}", page {page}):
{text}"""


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def lang_of(text: str) -> str:
    return "ta" if tamil_ratio(text) > 0.3 else "en"


# ---------------- draft ----------------
def sample_chunks(chunks: list[dict], n: int, seed: int = 7) -> list[dict]:
    """Spread samples evenly over documents and pages; skip tiny chunks."""
    rng = random.Random(seed)
    pool = [c for c in chunks if len(c["text"]) >= 250]
    by_doc: dict[str, list[dict]] = {}
    for c in pool:
        by_doc.setdefault(c["doc_id"], []).append(c)
    out: list[dict] = []
    docs = list(by_doc)
    for d in docs:
        rng.shuffle(by_doc[d])
    while len(out) < n and any(by_doc.values()):
        for d in docs:
            if by_doc[d] and len(out) < n:
                out.append(by_doc[d].pop())
    return out


def parse_json_obj(s: str) -> dict | None:
    s = re.sub(r"^```(?:json)?|```$", "", s.strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", s, flags=re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def draft(n: int, lang: str, cross: bool) -> None:
    from eval.llm import chat
    from retrieval.store import load_chunks

    chunks = list(load_chunks().values())
    existing = read_jsonl(DRAFT_FILE)
    done = {d["source_chunk"] for d in existing}
    rows = existing
    for c in sample_chunks([c for c in chunks if c["chunk_id"] not in done], n):
        src = "ta" if c["language"] == "ta" else "en"
        target = {"auto": src, "en": "en", "ta": "ta"}[lang]
        if cross:
            target = "en" if src == "ta" else "ta"
        language = "Tamil (தமிழ்)" if target == "ta" else "English"
        try:
            raw = chat([{"role": "user", "content": DRAFT_PROMPT.format(
                language=language, title=c["title"], page=c["page"], text=c["text"][:1800])}], json_mode=True)
        except Exception as e:  # noqa: BLE001
            print("LLM error:", e)
            break
        obj = parse_json_obj(raw)
        if not obj or not obj.get("question"):
            print("skip (unparseable):", raw[:80])
            continue
        rows.append({"id": f"d{len(rows) + 1:03d}", "status": "draft", "source_chunk": c["chunk_id"],
                     "question": obj["question"].strip(), "language": target, "type": "single_hop",
                     "gold": [{"doc_id": c["doc_id"], "page": c["page"]}],
                     "gold_answer": str(obj.get("answer", "")).strip(),
                     "answer_keywords": [str(k) for k in obj.get("keywords", [])][:3],
                     "source_needs_review": bool(c.get("needs_review")), "notes": ""})
        write_jsonl(DRAFT_FILE, rows)
        print(f"drafted {len(rows)}: {rows[-1]['question'][:80]}")
    print(f"{len(rows)} drafts in {DRAFT_FILE}. Next: python -m eval.rag_questions review")


# ---------------- review ----------------
def review() -> None:
    from retrieval.store import load_chunks

    chunks = load_chunks()
    drafts = read_jsonl(DRAFT_FILE)
    accepted = read_jsonl(Q_FILE)
    todo = [d for d in drafts if d["status"] == "draft"]
    print(f"{len(todo)} drafts to review. [a]ccept  [q]uestion edit  [n]answer edit  [k]eywords edit  [r]eject  [s]kip  [x]quit")
    for d in todo:
        c = chunks.get(d["source_chunk"])
        print("\n" + "=" * 90)
        if c:
            print(f"{c['title']} p{c['page']} ({c['extraction']}{', NEEDS REVIEW - check the scan' if c.get('needs_review') else ''})")
            print(c["text"][:1200])
        print("-" * 90)
        print(f"Q: {d['question']}\nA: {d['gold_answer']}\nKeywords: {d['answer_keywords']}")
        while True:
            cmd = input("> ").strip().lower()
            if cmd == "q":
                d["question"] = input("question: ").strip() or d["question"]
            elif cmd == "n":
                d["gold_answer"] = input("answer: ").strip() or d["gold_answer"]
            elif cmd == "k":
                d["answer_keywords"] = [k.strip() for k in input("keywords (comma separated): ").split(",") if k.strip()]
            elif cmd in {"a", "r", "s", "x"}:
                break
        if cmd == "x":
            break
        if cmd == "a":
            d["status"] = "accepted"
            accepted.append({"id": f"q{len(accepted) + 1:03d}", "question": d["question"], "language": lang_of(d["question"]),
                             "type": d["type"], "gold": d["gold"], "gold_answer": d["gold_answer"],
                             "answer_keywords": d["answer_keywords"], "notes": d["notes"]})
            write_jsonl(Q_FILE, accepted)
        elif cmd == "r":
            d["status"] = "rejected"
        write_jsonl(DRAFT_FILE, drafts)
    print(f"{len(accepted)} questions in {Q_FILE}")


# ---------------- add (manual) ----------------
def add() -> None:
    rows = read_jsonl(Q_FILE)
    print("Add questions (empty question to stop). Gold pages look like: pm_kisan:3, pm_kisan:5, go_142:12")
    while True:
        q = input("\nquestion: ").strip()
        if not q:
            break
        t = ""
        while t not in TYPES:
            t = input(f"type {TYPES}: ").strip()
        gold = []
        if t != "unanswerable":
            for part in input("gold pages (doc_id:page, ...): ").split(","):
                if ":" in part:
                    d, p = part.strip().rsplit(":", 1)
                    gold.append({"doc_id": d.strip(), "page": int(p)})
        ans = input("gold answer: ").strip()
        kws = [k.strip() for k in input("keywords (comma separated): ").split(",") if k.strip()]
        rows.append({"id": f"q{len(rows) + 1:03d}", "question": q, "language": lang_of(q), "type": t, "gold": gold,
                     "gold_answer": ans, "answer_keywords": kws, "notes": ""})
        write_jsonl(Q_FILE, rows)
    print(f"{len(rows)} questions in {Q_FILE}")


# ---------------- validate ----------------
def validate(path: Path = Q_FILE, chunks: dict | None = None) -> tuple[list[str], dict]:
    from retrieval.store import load_chunks

    chunks = chunks if chunks is not None else load_chunks()
    pages = {(c["doc_id"], int(c["page"])): c["language"] for c in chunks.values()}
    qs = read_jsonl(path)
    errors: list[str] = []
    ids = Counter(q["id"] for q in qs)
    counts, xling = Counter(), 0
    for q in qs:
        qid = q["id"]
        if ids[qid] > 1:
            errors.append(f"{qid}: duplicate id")
        if q["type"] not in TYPES:
            errors.append(f"{qid}: bad type {q['type']!r}")
        if q["type"] == "unanswerable" and q["gold"]:
            errors.append(f"{qid}: unanswerable question must have empty gold")
        if q["type"] != "unanswerable" and not q["gold"]:
            errors.append(f"{qid}: needs at least one gold page")
        if q["type"] == "multi_hop" and len({(g['doc_id'], g['page']) for g in q["gold"]}) < 2:
            errors.append(f"{qid}: multi_hop needs >= 2 gold pages")
        for g in q["gold"]:
            if (g["doc_id"], int(g["page"])) not in pages:
                errors.append(f"{qid}: gold page {g['doc_id']}:{g['page']} has no chunks (wrong id/page or empty OCR page)")
        if q["type"] != "unanswerable" and q["type"] != "multi_hop" and not q.get("answer_keywords"):
            errors.append(f"{qid}: add answer_keywords so answers can be scored automatically")
        if lang_of(q["question"]) != q["language"]:
            errors.append(f"{qid}: language field does not match the question script")
        counts[q["type"]] += 1
        gl = {pages.get((g["doc_id"], int(g["page"]))) for g in q["gold"]}
        if q["gold"] and gl and lang_of(q["question"]) not in gl and gl != {None}:
            xling += 1
    summary = {"total": len(qs), "by_type": dict(counts), "cross_lingual": xling}
    return errors, summary


def cmd_validate() -> int:
    errors, s = validate()
    print(f"{s['total']} questions | by type: {s['by_type']} | cross-lingual (question language != gold page language): {s['cross_lingual']}")
    for t, target in TARGETS.items():
        have = s["by_type"].get(t, 0)
        print(f"  {t:13s} {have:3d} / {target}" + ("" if have >= target else "   <- need more"))
    print(f"  cross_lingual {s['cross_lingual']:3d} / {TARGET_XLING}")
    for e in errors:
        print("ERROR", e)
    return 1 if errors else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draft")
    d.add_argument("--n", type=int, default=40)
    d.add_argument("--lang", choices=["auto", "en", "ta"], default="auto", help="auto = same language as the chunk")
    d.add_argument("--cross", action="store_true", help="ask in the OTHER language than the chunk (cross-lingual questions)")
    sub.add_parser("review")
    sub.add_parser("add")
    sub.add_parser("validate")
    a = ap.parse_args()
    if a.cmd == "draft":
        draft(a.n, a.lang, a.cross)
    elif a.cmd == "review":
        review()
    elif a.cmd == "add":
        add()
    else:
        sys.exit(cmd_validate())


if __name__ == "__main__":
    main()
