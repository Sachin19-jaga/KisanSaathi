from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Neo4j
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "kisansaathi123"

    # Vector store
    chroma_dir: str = "./chroma_db"
    chroma_collection: str = "kisansaathi_chunks"

    # Models
    embedding_model: str = "BAAI/bge-m3"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"

    # LLM (answering)
    ollama_base_url: str = "http://localhost:11434"
    answer_model: str = "qwen2.5:3b"

    # LLM (graph extraction)
    extraction_provider: str = ""
    extraction_model: str = ""
    extraction_api_key: str = ""

# OCR
    ocr_lang: str = "tam+eng"
    ocr_dpi: int = 400
    ocr_mode: str = "auto"
    ocr_tables: bool = True
    tessdata_dir: str = ""

    # Retrieval / generation (Phase 2)
    embedding_backend: str = "bge-m3"  # bge-m3 | hash (tests only)
    reranker_backend: str = "cross-encoder"  # cross-encoder | none
    top_k: int = 5
    candidate_k: int = 30
    rrf_k: int = 60
    rerank_candidates: int = 15  # candidates sent to the cross-encoder (~0.5s each on CPU); eval: same MRR/recall as 30
    rerank_chars: int = 1500  # max chars of each candidate passed to the reranker
    query_cache_size: int = 128  # identical repeated questions are answered from memory (0 = off)
    warmup_on_start: bool = True  # preload embedder, reranker and BM25 at startup
    rerank_min_score: float = 0.15  # below this the answer is "not found" (tune in Phase 3)
    max_context_chars: int = 1400
    llm_temperature: float = 0.1
    llm_num_ctx: int = 8192
    llm_timeout: int = 240
    llm_num_predict: int = 450
    llm_keep_alive: str = "30m"
    attribution_enabled: bool = True  # re-attribute citations to the passage that supports each sentence
    attribution_method: str = "hybrid"  # lexical | embedding | hybrid
    attribution_keep_ratio: float = 0.9  # keep the model's own citation if it supports nearly as well as the best
    attribution_weak_lex: float = 0.15  # below both thresholds a sentence counts as unsupported
    attribution_weak_emb: float = 0.45

    # App
    app_env: str = "dev"
    log_level: str = "INFO"
    data_dir: str = "./data"


@lru_cache
def get_settings() -> Settings:
    return Settings()

