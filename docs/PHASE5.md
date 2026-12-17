# Phase 5: GraphRAG (local, free) + human-approved graph

## Install
`python scripts/apply_phase5_patch.py && docker compose restart api`
Adds retrieval modes `graph` and `hybrid_graph` (pipeline, `/ask`, `/search`, the evaluation), `GET /graph/link`, a route
summary in the retrieval report, and Makefile targets. It also edits two Phase 2 test assertions: `graph` used to be an
invalid mode, now a made-up one is used instead. Nothing is deleted from Neo4j or Chroma; no re-indexing is needed.

## Step 1: a small graph where every fact is verified (about an hour)
Your extractor stays untouched; you only approve what it proposes.
1. Open `data/graph/doc_schemes.json`, set the default scheme of the PM-KISAN document (e.g. `"PM-KISAN"`).
2. `docker compose exec api python -m graph.extract --only pm_kisan` (use the doc id from `doc_schemes.json`; ~40 chunks, resumable).
3. `make g-approve-export` (appends up to 50 unseen facts to `data/graph/approval_review.csv`; `make g-approve-export ONLY=<doc id>` for another document).
4. Open the CSV. Put `1` in `approve(1|0)` for facts the passage really states, `0` for the rest. You may fix the `scheme` / `object` text.
   You can also add rows by hand (chunk_id, scheme, relation, object, evidence, approve=1).
5. `make g-approve-report` (how many were approved), `make g-approve-apply` (writes `data/graph/graph_approved.json`),
   `make g-approve-load` (upserts into Neo4j; MERGE only, never deletes or resets).
Your earlier `precision_review.csv` is never modified. Expect a much higher approval rate on the English PM-KISAN text than the 1/12 you saw on the Tamil GO.

## Step 2: how graph retrieval works (retrieval/graph_retrieval.py)
1. **Entity linking**: finds schemes named in the question via aliases (English, Tamil inflections, typo tolerant, word boundaries).
2. **hybrid_graph** (the main mode): only passages from the linked scheme's documents compete; graph-evidence passages are added to the
   pool and get a small bonus; the relation the question asks about (documents / eligibility / amount / department / group) is preferred;
   then the reranker decides. This is the fix for "answer mixes figures from another scheme".
3. **Safe fallbacks** to plain `hybrid_rerank` when no scheme is recognised, the scheme has no facts, or its documents barely match
   (`ranks["route"]` shows which path was taken; the not-found threshold uses the raw rerank score).
4. **graph** (graph only, config C): evidence passages for the linked scheme; returns nothing if no scheme is linked, so it is a fair baseline.
Neo4j is queried live when it holds schemes; otherwise only `graph_approved.json` is used. Raw `graph.json` is never loaded (`GRAPH_BACKEND=auto|neo4j|json|off`, `GRAPH_FILE` must point to an approved graph file).

## Check it
- `make g-link Q="What documents are needed for PM-KISAN?"` shows the linked scheme, the relation asked and the facts with evidence quotes.
- `make search Q="..." MODE=hybrid_graph`, compare with `MODE=hybrid_rerank`.
- `make rag-eval` now runs six modes and prints which route each graph question took. `make rag-answers` with
  `docker compose exec api python -m eval.rag_eval answers --mode hybrid_graph` for answer quality.

## Caveats
- Only questions about a scheme that is in your graph can benefit; everything else falls back and scores the same as `hybrid_rerank`.
  If most of your 30 questions are about the GO, expect little overall change; look at the PM-KISAN questions and the `scoped` routes.
- A tiny, verified graph proves the mechanism, not scale. Add multi-hop questions that name two schemes or ask for a scheme's documents
  AND amount, and add more documents, before claiming a multi-hop improvement.
- Scope relies on facts' documents, so a scheme discussed in a document with no approved fact is not covered (hence the fallbacks).
- Tested with hash embeddings, JSON graph and fake Neo4j sessions; real bge-m3/reranker/Neo4j behaviour is unverified until you run it.
