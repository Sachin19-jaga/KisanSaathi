# Phase 2: baseline RAG

## Install (does not overwrite your files)
1. Unzip the overlay into the project root (it only adds new files).
2. `python scripts/apply_phase2_patch.py` (idempotent: edits config.py, api/main.py, requirements.txt, Dockerfile,
   docker-compose.yml, .env, .env.example, Makefile; prints any manual step it could not do).
3. `docker compose up -d --build`  (first build installs CPU PyTorch + sentence-transformers).
4. `make index`  (first run downloads bge-m3, ~2.3 GB, into the `hf_cache` volume; then embeds `chunks.jsonl`).
5. `make search Q="PM-KISAN eligibility" MODE=hybrid` and `make ask Q="..."`.
   The first `hybrid_rerank` query also downloads bge-reranker-v2-m3 (~2.3 GB).

Memory: bge-m3 + the reranker need about 5-6 GB RAM inside the container. If it crashes or is killed, raise
WSL2 memory (`%UserProfile%\.wslconfig` -> `[wsl2] memory=10GB`, then `wsl --shutdown`).

## What was built
| Piece | File | Notes |
|---|---|---|
| Embeddings | `retrieval/embed.py` | bge-m3 (normalised); `hash` fake backend for tests only |
| Index | `retrieval/index.py` | ChromaDB cosine; incremental (re-embeds only new/changed chunks, removes deleted) |
| Keyword search | `retrieval/bm25.py`, `tokenize.py` | Tamil-aware tokens + 5-grapheme prefix stems for inflected words |
| Fusion | `retrieval/hybrid.py` | Reciprocal Rank Fusion (k=60) |
| Reranker | `retrieval/rerank.py` | bge-reranker-v2-m3 cross-encoder, scores 0..1 |
| Pipeline | `retrieval/pipeline.py` | modes: `vector`, `bm25`, `hybrid`, `hybrid_rerank` (the A/B configs of the Phase 7 comparison) |
| Answering | `generation/*` | Ollama chat, grounded prompt, `[n]` citations, answers in the question's language |
| API | `api/rag.py` | `POST /ask`, `GET /search`, `POST /admin/reindex` |

Behaviour worth knowing
- **Not found, no LLM call:** if the best reranker score is below `RERANK_MIN_SCORE` (0.15) the API answers
  "not found in the documents" instead of letting the model guess. This number is a starting guess; tune it in Phase 3
  using the 5 unanswerable questions.
- **OCR safety:** chunks from scanned pages are marked `scanned page` in the prompt. If an answer cites one, the response
  adds a note to verify numbers. Every answer also carries a "verify on the official portal" note (`notes` field).
- `GET /search` and `python -m retrieval.cli` show retrieval only, so you can debug retrieval before blaming the LLM.

## What was and wasn't tested
Tested (12 tests, `make test-rag`): tokenizer, RRF maths, incremental indexing, all four retrieval modes, Tamil
stem matching, prompt, citations, OCR note, not-found paths, API status codes.
**Not tested here:** the real bge-m3 / reranker models and Ollama (no access to model downloads in the build
environment). Those tests use fake embeddings, so real retrieval quality, speed and the 0.15 threshold are unknown until you run them.

## First things to check on your machine
1. `make index` finishes and reports `total` = your chunk count.
2. `make search Q="..." MODE=vector` for 5 questions in English and 5 in Tamil: are the right chunks in the top 5?
3. Same with `MODE=bm25`, `hybrid`, `hybrid_rerank`. Note which mode wins (this becomes your first evaluation result).
4. Rerank latency on CPU: if it is > 10 s, set `CANDIDATE_K=15`.
5. `make ask Q="..."` in Tamil and English; check citations point at the right page and the answer is in the right language.
