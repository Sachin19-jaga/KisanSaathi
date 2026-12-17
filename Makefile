up:
	docker compose up -d --build

down:
	docker compose down

logs:
	docker compose logs -f api

health:
	curl -s http://localhost:8000/health | python -m json.tool

test:
	docker compose exec api pytest -q eval/test_health.py

neo4j-browser:
	@echo "Open http://localhost:7474  (user: neo4j / pass: see .env)"

ingest:
	docker compose exec api python -m ingestion.run

sample:
	docker compose exec api python scripts/sample_chunks.py 20

sample-ocr:
	docker compose exec api python scripts/sample_chunks.py 10 --ocr

test-all:
	docker compose exec api pytest -q eval/

# ---- Phase 2: retrieval + RAG ----
index:
	docker compose exec api python -m retrieval.index

reindex:
	docker compose exec api python -m retrieval.index --rebuild

# make search Q="PM-KISAN eligibility" MODE=hybrid
search:
	docker compose exec api python -m retrieval.cli "$(Q)" --mode $(or $(MODE),hybrid_rerank)

# make ask Q="சிறு விவசாயிகளுக்கு என்ன திட்டங்கள் உள்ளன?"
ask:
	docker compose exec api python -m retrieval.cli "$(Q)" --ask

test-rag:
	docker compose exec -e EMBEDDING_BACKEND=hash -e RERANKER_BACKEND=none api pytest -q eval/test_rag.py

# ---- Phase 3: evaluation ----
q-draft:
	docker compose exec api python -m eval.rag_questions draft --n 40

q-draft-cross:
	docker compose exec api python -m eval.rag_questions draft --n 10 --cross

q-review:
	docker compose exec api python -m eval.rag_questions review

q-add:
	docker compose exec api python -m eval.rag_questions add

q-validate:
	docker compose exec api python -m eval.rag_questions validate

rag-eval:
	docker compose exec api python -m eval.rag_eval retrieval

rag-answers:
	docker compose exec api python -m eval.rag_eval answers --export-review 30

rag-report:
	docker compose exec api python -m eval.rag_eval report

# ---- Phase 4: knowledge graph (all local) ----
g-extract-sample:
	docker compose exec api python -m graph.extract --limit 20

g-extract:
	docker compose exec api python -m graph.extract

g-extract-7b:
	docker compose exec api python -m graph.extract --model qwen2.5:7b

g-resolve:
	docker compose exec api python -m graph.resolve --suggest-merges

g-load:
	docker compose exec api python -m graph.load_neo4j

g-stats:
	docker compose exec api python -m graph.load_neo4j --stats

g-review-export:
	docker compose exec api python -m graph.review export --n 100

g-review-report:
	docker compose exec api python -m graph.review report

test-graph:
	docker compose exec -e EMBEDDING_BACKEND=hash -e RERANKER_BACKEND=none api pytest -q eval/test_graph.py

# ---- Phase 5: GraphRAG (local) ----
g-approve-export:
	docker compose exec api python -m graph.approve export --n 50 --only $(or $(ONLY),pm_kisan)

g-approve-report:
	docker compose exec api python -m graph.approve report

g-approve-apply:
	docker compose exec api python -m graph.approve apply

g-approve-load:
	docker compose exec api python -m graph.approve load

# make g-link Q="What documents are needed for PM-KISAN?"
g-link:
	docker compose exec api python -c "import json,sys,urllib.request,urllib.parse as u; print(json.dumps(json.load(urllib.request.urlopen('http://localhost:8000/graph/link?q='+u.quote(sys.argv[1]))),ensure_ascii=False,indent=1))" "$(Q)"

test-graphrag:
	docker compose exec -e EMBEDDING_BACKEND=hash -e RERANKER_BACKEND=none api pytest -q eval/test_graphrag.py

# ---- Phase 6: web UI ----
ui-build:
	docker run --rm -v "$(CURDIR)/frontend":/app -w /app node:20-alpine sh -c "npm ci && npm run build"

ui-test:
	docker run --rm -v "$(CURDIR)/frontend":/app -w /app node:20-alpine sh -c "npm ci && npm test"

# live-reload dev server on http://localhost:5173 (proxies the API on :8000)
ui-dev:
	docker run --rm -it -p 5173:5173 -e API_URL=http://host.docker.internal:8000 --add-host=host.docker.internal:host-gateway -v "$(CURDIR)/frontend":/app -w /app node:20-alpine sh -c "npm ci && npm run dev -- --host"

whisper-warm:
	docker compose exec api python -c "from api.ui_routes import _get_whisper; _get_whisper(); print('whisper model ready')"

test-ui-api:
	docker compose exec api pytest -q eval/test_ui_api.py

ui-open:
	@echo Open http://localhost:8000/app/
