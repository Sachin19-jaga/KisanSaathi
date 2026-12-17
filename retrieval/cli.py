"""Inspect retrieval without the LLM:
    python -m retrieval.cli "PM-KISAN eligibility for small farmers" --mode hybrid_rerank -k 5
    python -m retrieval.cli "விவசாயிகளுக்கு நிதி உதவி" --mode bm25
    python -m retrieval.cli "..." --ask        # full answer with the LLM
"""
import argparse
import json

from retrieval.pipeline import MODES, retrieve


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--mode", default="hybrid_rerank", choices=MODES)
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--ask", action="store_true")
    a = ap.parse_args()

    if a.ask:
        from generation.answer import answer_question

        print(json.dumps(answer_question(a.query, mode=a.mode, k=a.k), ensure_ascii=False, indent=2))
        return
    for i, h in enumerate(retrieve(a.query, a.mode, a.k), 1):
        c = h.chunk
        flag = " [OCR-review]" if c.get("needs_review") else ""
        print(f"\n#{i} score={h.score:.4f} ranks={h.ranks} | {c['title']} p{c['page']} ({c['language']}, {c['extraction']}){flag}")
        print("   " + c["text"][:300].replace("\n", " "))


if __name__ == "__main__":
    main()
