# Phase 4: knowledge graph (100% local and free)

Uses only: Ollama (local LLM), bge-m3 (local embeddings), your existing Neo4j container. No API keys.

## Install
`python scripts/apply_phase4_patch.py && docker compose restart api` (adds Makefile targets and `/graph/*` routes).
No new Python packages are needed.

## Why it is built this way (weak local models)
- **Star schema around `Scheme`**: every fact is `scheme -[OFFERS | REQUIRES_ELIGIBILITY | REQUIRES_DOC | ADMINISTERED_BY | TARGETS]-> thing`.
  Small models do this reliably, and it is exactly what stops answers from mixing figures of different schemes.
- **Grounded extraction**: the model must return the *exact quote* that states each fact. Code then checks the quote is in
  the passage, every number in the fact is in the passage, and the scheme is named in the passage (or is the document's
  default scheme). Anything else is dropped (and counted, with the reason). This favours precision over recall on purpose.
- **Structured output**: Ollama's JSON-schema mode forces valid JSON (falls back to plain JSON mode on old Ollama).
- **Resumable**: results are cached per (chunk text, model, prompt version); stop and restart freely.
- **Conservative entity resolution**: alias file + same-language fuzzy match. English<->Tamil scheme names are never merged
  automatically; candidates go to `graph_merge_candidates.csv` for you to approve in `graph/aliases.json`.

## Workflow
| Step | Command | Notes |
|---|---|---|
| 1 | `make g-extract-sample` | 20 relevant chunks; creates `data/graph/doc_schemes.json` (fill in a default scheme per document, e.g. `"pm_kisan_guidelines": "PM-KISAN"`, leave the GO blank), then run again |
| 2 | `make g-review-export` then fill `correct` (1/0) in `data/graph/precision_review.csv`, then `make g-review-report` | judge against the passage text shown; 30-50 facts is enough for a first read |
| 3 | `make g-extract` | full run; resumable; start it before you go to sleep. Check `keep_rate` and precision first |
| 4 | `make g-resolve` | builds `data/graph/graph.json`; review `graph_merge_candidates.csv`, add approved names to `graph/aliases.json`, re-run |
| 5 | `make g-load`, `make g-stats` | upserts into Neo4j (`--reset` only deletes this project's labels) |
| 6 | browse http://localhost:7474 | `MATCH (s:Scheme)-[e:OFFERS]->(b) RETURN s.id, b.name, b.amounts, e.pages, e.evidence` |
| 7 | `GET /graph/scheme?name=kisan` | a scheme with each fact, its evidence quote and page |

Model choice: start with the model you have (`qwen2.5:3b`). If your RAM allows (about 8 GB free), try `make g-extract-7b` on the same
20 chunks and compare precision from step 2; a better extractor is the single biggest quality lever. Extraction time is not
known in advance: the sample run logs seconds per chunk so you can extrapolate (expect tens of seconds per chunk on CPU).

## Caveats
- A 3B model will have low recall (it misses facts) and weak Tamil extraction; expect the PM-KISAN English document to
  give a much better graph than the Tamil GO. Report precision and recall honestly (precision comes from step 2).
- Extraction runs on the indexed (OCR) text, so OCR errors are inherited. That is consistent with the Phase 3 decision.
- The graph does not change answers yet. Phase 5 adds graph retrieval and scheme-scoped filtering.
- Tested with a fake LLM and a fake Neo4j session (no Docker/Ollama/Neo4j here): real model output quality, extraction speed
  and Cypher behaviour on your Neo4j version are unverified until you run it.
- Aliases in `graph/aliases.json` (PM-KISAN, PMFBY, KCC) are a starting seed; check the Tamil names against your documents.
