"""Phase 3 evaluation runner.

    python -m eval.rag_eval retrieval                       # compare vector / bm25 / hybrid / hybrid_rerank
    python -m eval.rag_eval answers --mode hybrid_rerank    # answer quality (needs Ollama)
    python -m eval.rag_eval answers --limit 10 --export-review 30 --judge
    python -m eval.rag_eval report                          # merge manual scores into the summary

Outputs go to eval/results/rag/. Question format: see eval/rag_questions.py.
"""
import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean

from eval import rag_metrics as M
from eval.rag_questions import Q_FILE, lang_of, read_jsonl
from generation import answer as ans

OUT = Path("eval/results/rag")
KS = (1, 3, 5, 10)


def split_of(qid: str) -> str:
    """Stable 60/40 dev/test split by question id. Tune k, thresholds, stemming on dev; report test once."""
    import hashlib

    return "dev" if int(hashlib.md5(qid.encode()).hexdigest(), 16) % 10 < 6 else "test"


def gold_set(q: dict) -> set[tuple[str, int]]:
    return {(g["doc_id"], int(g["page"])) for g in q["gold"]}


def page_langs(chunks: dict) -> dict:
    return {(c["doc_id"], int(c["page"])): c["language"] for c in chunks.values()}


def question_tags(q: dict, pl: dict) -> list[str]:
    tags = [q["type"], f"lang={q['language']}"]
    gl = {pl.get(p) for p in gold_set(q)} - {None}
    if gl and q["language"] not in gl:
        tags.append("cross_lingual")
    return tags


def _agg(rows: list[dict], keys: list[str]) -> dict:
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if r.get(k) is not None and r[k] == r[k]]  # drop None/NaN
        out[k] = round(mean(vals), 3) if vals else None
    return out


def _table(title: str, header: list[str], rows: list[list]) -> str:
    fmt = lambda v: "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))  # noqa: E731
    lines = [f"\n### {title}", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in rows]
    return "\n".join(lines)


# ---------------- retrieval ----------------
def run_retrieval(questions: list[dict], modes: list[str], chunks: dict, retrieve_fn=None) -> tuple[list[dict], dict]:
    from retrieval.pipeline import retrieve

    retrieve_fn = retrieve_fn or retrieve
    pl = page_langs(chunks)
    rows, neg_scores = [], defaultdict(list)
    for q in questions:
        for mode in modes:
            t0 = time.time()
            hits = retrieve_fn(q["question"], mode, max(KS))
            dt = time.time() - t0
            if q["type"] == "unanswerable":
                if mode == "hybrid_rerank" and hits:
                    neg_scores["neg"].append(hits[0].score)
                continue
            ranked = M.page_ranking([h.chunk for h in hits])
            m = M.retrieval_metrics(ranked, gold_set(q), KS)
            rows.append({"id": q["id"], "mode": mode, "tags": question_tags(q, pl), "sec": round(dt, 2), "route": (hits[0].ranks.get("route", "") if hits else ""), **m,
                         "top_score": hits[0].score if hits else 0.0})
    pos = [r["top_score"] for r in rows if r["mode"] == "hybrid_rerank"]
    return rows, {"pos": pos, "neg": neg_scores["neg"]}


def retrieval_report(rows: list[dict], scores: dict) -> str:
    keys = ["hit@1", "hit@3", "hit@5", "hit@10", "recall@5", "all@5", "mrr", "ndcg@5", "sec"]
    modes = sorted({r["mode"] for r in rows}, key=["vector", "bm25", "hybrid", "hybrid_rerank", "graph", "hybrid_graph"].index)
    out = [_table("Retrieval, all answerable questions (page-level gold)", ["mode", "n"] + keys,
                  [[m, sum(r["mode"] == m for r in rows)] + list(_agg([r for r in rows if r["mode"] == m], keys).values())
                   for m in modes])]
    tags = sorted({t for r in rows for t in r["tags"]})
    for metric in ("hit@5", "mrr"):
        out.append(_table(f"{metric} by slice", ["slice", "n"] + modes,
                          [[t, sum(t in r["tags"] and r["mode"] == modes[0] for r in rows)] +
                           [_agg([r for r in rows if r["mode"] == m and t in r["tags"]], [metric])[metric] for m in modes]
                           for t in tags]))
    for gm in ("graph", "hybrid_graph"):
        rs = [r["route"] or "no_result" for r in rows if r["mode"] == gm]
        if rs:
            out.append(f"\nRoutes taken by {gm}: " + ", ".join(f"{k}={rs.count(k)}" for k in sorted(set(rs))) +
                       "  (only `scoped` / `graph` questions can benefit from the graph)")
    th = M.suggest_threshold(scores["pos"], scores["neg"])
    out.append("\n### Not-found threshold (hybrid_rerank top score)\n" + json.dumps(th, ensure_ascii=False, indent=2))
    if th.get("threshold") is not None and not th["reliable"]:
        out.append("Only %d unanswerable questions: write 15+ before trusting this threshold." % th["n_unanswerable"])
    return "\n".join(out)


# ---------------- answers ----------------
JUDGE_PROMPT = """You are grading an answer from a farmer-assistance bot.
Question: {q}
Reference answer: {gold}
Bot answer: {ans}
Is the bot answer consistent with the reference answer (same key facts and numbers)?
Return JSON only: {{"verdict": "correct" | "partial" | "wrong"}}"""


def run_answers(questions: list[dict], mode: str, chunks: dict, judge_fn=None, answer_fn=None) -> list[dict]:
    answer_fn = answer_fn or ans.answer_question
    pl = page_langs(chunks)
    rows = []
    for q in questions:
        t0 = time.time()
        try:
            r = answer_fn(q["question"], mode=mode, k=5)
        except Exception as e:  # noqa: BLE001
            rows.append({"id": q["id"], "tags": question_tags(q, pl), "error": str(e)[:200]})
            continue
        gold = gold_set(q)
        ctx = "\n".join(s["snippet"] for s in r["sources"])
        refused = M.is_refusal(r["answer"], r["found"])
        row = {"id": q["id"], "tags": question_tags(q, pl), "type": q["type"], "refused": float(refused),
               "lang_ok": float(lang_of(r["answer"]) == q["language"]) if not refused else None,
               "sec": round(time.time() - t0, 1), "answer": r["answer"], "found": r["found"]}
        if q["type"] == "unanswerable":
            row["correct_refusal"] = float(refused)
        else:
            row["false_refusal"] = float(refused)
            if not refused:
                row["keyword_score"] = M.keyword_score(r["answer"], q.get("answer_keywords", []))
                row.update(M.citation_metrics(r["citations"], gold))
                if r.get("answer_raw") is not None:  # citations as the model wrote them, before repair
                    raw_idx = ans.cited_numbers(r["answer_raw"], len(r["sources"]))
                    raw = M.citation_metrics([r["sources"][i - 1] for i in raw_idx], gold)
                    row.update({f"raw_{k}": v for k, v in raw.items()})
                row["retrieved_gold"] = float(bool({(s["doc_id"], int(s["page"])) for s in r["sources"]} & gold))
                               # Validate numbers against final cited sources only.
                final_citations = r.get("citations", [])

                if final_citations:
                    cited_keys = {
                        (s["doc_id"], int(s["page"]))
                        for s in final_citations
                    }

                    cited_context = "\n".join(
                        c["text"]
                        for c in chunks.values()
                        if (
                            c["doc_id"],
                            int(c["page"])
                        ) in cited_keys
                    )
                else:
                    cited_context = _full_context(r, chunks)

                g = M.number_grounding(
                    r["answer"],
                    cited_context,
                )

                row["ungrounded_numbers"] = g["ungrounded_rate"]
                row["ungrounded_list"] = g["ungrounded"]
                if judge_fn:
                    row["judge"] = judge_fn(q, r["answer"])
        rows.append(row)
    return rows


def _full_context(r: dict, chunks: dict) -> str:
    """Full text of every chunk shown to the LLM (snippets are truncated)."""
    keys = {(s["doc_id"], int(s["page"])) for s in r["sources"]}
    return "\n".join(c["text"] for c in chunks.values() if (c["doc_id"], int(c["page"])) in keys)


def llm_judge(q: dict, answer: str) -> str:
    from eval.llm import chat
    from eval.rag_questions import parse_json_obj

    obj = parse_json_obj(chat([{"role": "user", "content": JUDGE_PROMPT.format(q=q["question"], gold=q["gold_answer"], ans=answer)}],
                              json_mode=True)) or {}
    return obj.get("verdict", "unparsed")


def answers_report(rows: list[dict]) -> str:
    ok = [r for r in rows if "error" not in r]
    ans_rows = [r for r in ok if r["type"] != "unanswerable"]
    keys = ["false_refusal", "keyword_score", "raw_has_citation", "raw_cite_precision", "raw_cite_hit", "has_citation", "cite_precision", "cite_hit", "retrieved_gold",
            "ungrounded_numbers", "lang_ok", "sec"]
    out = [f"\n{len(rows)} questions, {len(rows) - len(ok)} errors"]
    out.append(_table("Answer quality (answerable questions)", ["slice", "n"] + keys,
                      [["all", len(ans_rows)] + list(_agg(ans_rows, keys).values())] +
                      [[t, sum(t in r["tags"] for r in ans_rows)] + list(_agg([r for r in ans_rows if t in r["tags"]], keys).values())
                       for t in sorted({t for r in ans_rows for t in r["tags"]})]))
    un = [r for r in ok if r["type"] == "unanswerable"]
    if un:
        out.append(f"\nUnanswerable questions correctly refused: {mean(r['correct_refusal'] for r in un):.2f} (n={len(un)})")
    judged = [r["judge"] for r in ans_rows if "judge" in r]
    if judged:
        out.append("LLM judge (self-judging with a small model is biased; use only as a rough signal): "
                   + json.dumps({v: judged.count(v) for v in set(judged)}))
    bad = [r for r in ans_rows if r.get("ungrounded_list")]
    if bad:
        out.append("\nAnswers containing numbers NOT found in the retrieved context (check these first):")
        out += [f"  {r['id']}: {r['ungrounded_list']}" for r in bad[:15]]
    return "\n".join(out)


def export_review(rows: list[dict], questions: dict, n: int, path: Path) -> None:
    import random

    ok = [r for r in rows if "error" not in r]
    sample = random.Random(1).sample(ok, min(n, len(ok)))
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "gold_answer", "system_answer", "human_score(0|0.5|1)", "notes"])
        for r in sample:
            q = questions[r["id"]]
            w.writerow([r["id"], q["question"], q["gold_answer"], r["answer"], "", ""])
    print(f"wrote {path}: fill human_score for each row, then run `report`")


def manual_summary(path: Path) -> str:
    if not path.exists():
        return ""
    scores = [float(r["human_score(0|0.5|1)"]) for r in csv.DictReader(path.open(encoding="utf-8"))
              if r["human_score(0|0.5|1)"].strip()]
    return f"\nManual score: {mean(scores):.2f} over {len(scores)} reviewed answers" if scores else ""


# ---------------- CLI ----------------
def _load(limit: int | None, split: str = "all"):
    from retrieval.store import load_chunks

    qs = read_jsonl(Q_FILE)
    if split != "all":
        qs = [q for q in qs if split_of(q["id"]) == split]
    if not qs:
        raise SystemExit(f"No questions in {Q_FILE}. Build them with `python -m eval.rag_questions draft/review/add`.")
    return (qs[:limit] if limit else qs), load_chunks()


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("retrieval")
    r.add_argument("--modes", default="vector,bm25,hybrid,hybrid_rerank,graph,hybrid_graph")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--split", choices=["all", "dev", "test"], default="all")
    a = sub.add_parser("answers")
    a.add_argument("--mode", default="hybrid_rerank")
    a.add_argument("--limit", type=int, default=0)
    a.add_argument("--judge", action="store_true")
    a.add_argument("--split", choices=["all", "dev", "test"], default="all")
    a.add_argument("--export-review", type=int, default=0)
    sub.add_parser("report")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.cmd == "retrieval":
        qs, chunks = _load(args.limit or None, args.split)
        rows, scores = run_retrieval(qs, args.modes.split(","), chunks)
        text = retrieval_report(rows, scores)
        (OUT / "retrieval_report.md").write_text(text, encoding="utf-8")
        (OUT / "retrieval_rows.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows), encoding="utf-8")
        print(text)
    elif args.cmd == "answers":
        qs, chunks = _load(args.limit or None, args.split)
        rows = run_answers(qs, args.mode, chunks, llm_judge if args.judge else None)
        text = answers_report(rows)
        (OUT / f"answers_{args.mode}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows), encoding="utf-8")
        (OUT / f"answers_report_{args.mode}.md").write_text(text, encoding="utf-8")
        if args.export_review:
            export_review(rows, {q["id"]: q for q in qs}, args.export_review, OUT / "manual_review.csv")
        print(text)
    else:
        print(manual_summary(OUT / "manual_review.csv") or "no manual scores yet")
        for p in sorted(OUT.glob("*_report*.md")):
            print(f"\n===== {p.name} =====\n{p.read_text(encoding='utf-8')}")


if __name__ == "__main__":
    main()
