# Phase 3: evaluation set + baseline numbers

## Install (does not overwrite your files)
1. Unzip the overlay into the project root.
2. `python scripts/apply_phase3_patch.py`, then `docker compose restart api`.
   It fixes the Phase 2 problems you reported: Qwen forgetting citations (reminder at the end of the prompt + one
   automatic retry; `/ask` now returns `citation_ok` and `citation_retry`) and slow Tamil answers (answer length cap
   `LLM_NUM_PREDICT`, and `keep_alive` so Ollama stops unloading the model between questions).

## Build the question set (eval/rag_gt/questions.jsonl)
| Step | Command | Notes |
|---|---|---|
| 1 | `make q-draft` | LLM drafts 40 single-hop questions from your chunks, spread over documents and pages |
| 2 | `make q-review` | accept / edit / reject each draft **against the passage** (for scanned pages check the scan, not the OCR text) |
| 3 | `make q-draft-cross` + `make q-review` | questions asked in the other language than the source (cross-lingual) |
| 4 | `make q-add` | write multi-hop and unanswerable questions yourself |
| 5 | `make q-validate` | checks every gold page exists, shows counts vs targets (40 / 25 / 5 + 10 cross-lingual) |

Gold is labelled by (doc_id, page), not chunk id, so re-chunking or OCR changes don't invalidate it.

## Run the evaluation
- `make rag-eval`: vector vs bm25 vs hybrid vs hybrid_rerank. hit@k, recall@k, all@k (multi-hop coverage), MRR, nDCG@5, latency; sliced by type, language and cross-lingual. Also suggests the not-found threshold from your unanswerable questions.
- `make rag-answers`: answer quality: keyword score, citation rate and citation correctness, **numbers in the answer that are not in the retrieved context** (hallucinated figures), language match, false refusals, correct refusals. Writes `manual_review.csv` (30 answers): fill `human_score` (0 / 0.5 / 1), then `make rag-report`.
- Use `--split dev` while tuning and `--split test` once for the final numbers (stable 60/40 split by question id).

## Caveats
- **LLM-drafted questions are easy** (they share words with the passage, so retrieval looks better than it is). Keep at least half of the set hand-written, and word them the way a farmer would, not the way the document does.
- **Two documents are not enough** for multi-hop questions or meaningful cross-document retrieval. Collect 30+ before the final numbers; the framework needs no change.
- Gold answers on OCR'd pages are only as good as your reading of the scan.
- Keyword score is a cheap proxy. The optional `--judge` uses the same small model to grade itself, which is biased; trust the manual sample instead.
- The threshold suggestion needs 15+ unanswerable questions to be reliable (the report says so).
- With 3B Qwen, `rag-answers` on 40+ Tamil questions takes a while; use `--limit 10` first.
