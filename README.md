# KisanSaathi 🌱

Bilingual (Tamil + English) GraphRAG assistant for Tamil Nadu agriculture schemes.
Answers questions about eligibility, benefits and required documents with citations to official documents.

## Status
- [x] Phase 0: setup (repo, Docker Compose, config, health check)
- [ ] Phase 1: document collection + ingestion (pipeline built; add PDFs to data/raw and run `make ingest`)
- [ ] Phase 2: baseline RAG
- [ ] Phase 3: evaluation set + baseline numbers
- [ ] Phase 4: Neo4j knowledge graph
- [ ] Phase 5: graph-augmented retrieval
- [ ] Phase 6: voice + UI
- [ ] Phase 7: evaluation, deploy
- [ ] Phase 8 (optional): government document update engine

## Quick start
```bash
cp .env.example .env
docker compose up -d --build
curl http://localhost:8000/health
```
- API docs: http://localhost:8000/docs
- Neo4j Browser: http://localhost:7474 (neo4j / value of `NEO4J_PASSWORD`)
- LLM: run Ollama on the host (`ollama pull qwen2.5:7b`); the API reaches it via `host.docker.internal`.

## Layout
```
data/        raw PDFs, processed chunks, graph exports, sources.csv
ingestion/   parse, OCR, chunk
graph/       schema, extraction, dedupe, Neo4j loading
retrieval/   vector, BM25, hybrid, rerank, graph expansion, router
generation/  prompts, answer, citations
speech/      Whisper STT, TTS
api/         FastAPI app
frontend/    React UI
eval/        questions, metrics, results
```

## Retrieval configs compared (Phase 7)
A. Vector only · B. Hybrid + rerank · C. Graph only · D. Hybrid + rerank + graph expansion
