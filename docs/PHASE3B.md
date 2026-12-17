# Phase 3b: citation attribution repair

Problem measured in Phase 3: gold page retrieved for 96% of questions, but only 64% of answers cited a gold page
(citation precision 58%). The 3B model cites by habit.

## Install
`python scripts/apply_phase3b_patch.py && docker compose restart api` (idempotent; patches config.py,
generation/answer.py, eval/rag_eval.py).

## How it works (generation/attribution.py)
After the model answers, each sentence is scored against every retrieved passage:
- lexical support: share of the sentence's content words found in the passage (numbers count double; Tamil-aware tokens),
- embedding support (bge-m3), which also works across languages (Tamil answer, English passage).
The model's own citation is kept if it supports the sentence nearly as well as the best passage
(`ATTRIBUTION_KEEP_RATIO=0.9`); otherwise the best passage is cited. Sentences no passage supports (closing advice,
refusals) keep whatever the model wrote and are flagged `weak`; no citation is invented for them.

`/ask` now also returns `answer_raw` (what the model wrote) and `attribution` (per sentence: model vs final
citation, support score, `weak`, `changed`). Turn it off with `ATTRIBUTION_ENABLED=false`;
`ATTRIBUTION_METHOD` = `lexical` | `embedding` | `hybrid` (default).

## Measure it
`make rag-answers` now reports citation metrics twice in the same run: `raw_*` (as the model wrote them) and the
repaired ones. Compare `raw_cite_hit` vs `cite_hit` and `raw_cite_precision` vs `cite_precision`.
Then try `TOP_K=4` or `3` and, if your machine allows, `ANSWER_MODEL=qwen2.5:7b`, and compare again.

## Caveats
- It fixes *which passage is cited*, not whether the answer is right. Check keyword score and the manual review too.
- The "weak" thresholds (0.15 lexical, 0.45 embedding) are untuned guesses; look at `attribution` entries marked
  `weak` on a few real answers and adjust `ATTRIBUTION_WEAK_LEX` / `ATTRIBUTION_WEAK_EMB`.
- Cites at sentence level. A sentence combining facts from two passages gets the better-supported one only.
- Gold is page-level, so a correct citation to a neighbouring page of the same scheme still counts as a miss.
- Tested with fake embeddings; real bge-m3 behaviour on Tamil sentences is untested here.
