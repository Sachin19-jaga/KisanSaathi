"""Idempotent patch that wires Phase 2 into an EXISTING project without overwriting your files.

    python scripts/apply_phase2_patch.py

Edits: config.py, api/main.py, requirements.txt, Dockerfile, docker-compose.yml, .env, .env.example, Makefile.
Safe to run twice. Anything it cannot patch automatically is printed as a manual step.
"""
import re
from pathlib import Path

todo: list[str] = []


def rw(path: str, fn) -> None:
    p = Path(path)
    if not p.exists():
        return
    old = p.read_text(encoding="utf-8")
    new = fn(old)
    if new != old:
        p.write_text(new, encoding="utf-8")
        print(f"patched  {path}")
    else:
        print(f"ok       {path}")


# ---------------- config.py ----------------
CONFIG_BLOCK = '''    # Retrieval / generation (Phase 2)
    embedding_backend: str = "bge-m3"  # bge-m3 | hash (tests only)
    reranker_backend: str = "cross-encoder"  # cross-encoder | none
    top_k: int = 5
    candidate_k: int = 30
    rrf_k: int = 60
    rerank_min_score: float = 0.15  # below this the answer is "not found" (tune in Phase 3)
    max_context_chars: int = 1400
    llm_temperature: float = 0.1
    llm_num_ctx: int = 8192
    llm_timeout: int = 240

'''


def patch_config(t: str) -> str:
    if "candidate_k" in t:
        return t
    if "    # App" in t:
        return t.replace("    # App", CONFIG_BLOCK + "    # App", 1)
    if "\n\n@lru_cache" in t:
        return t.replace("\n\n@lru_cache", "\n" + CONFIG_BLOCK.rstrip("\n") + "\n\n\n@lru_cache", 1)
    todo.append("config.py: add the Phase 2 settings block (see scripts/apply_phase2_patch.py CONFIG_BLOCK)")
    return t


# ---------------- api/main.py ----------------
def patch_main(t: str) -> str:
    if "api.rag" in t:
        return t
    t2 = re.sub(r"(from config import get_settings\n)", r"\1from api.rag import router as rag_router\n", t, count=1)
    t2 = re.sub(r"(^app = FastAPI\(.*\)\n)", r"\1app.include_router(rag_router)\n", t2, count=1, flags=re.M)
    if "rag_router" not in t2 or "include_router" not in t2:
        todo.append("api/main.py: add `from api.rag import router as rag_router` and `app.include_router(rag_router)`")
        return t
    return t2


# ---------------- requirements / Dockerfile / compose ----------------
def patch_requirements(t: str) -> str:
    for line, key in (("sentence-transformers==3.3.1", "sentence-transformers"), ("rank-bm25==0.2.2", "rank-bm25"),
                      ("regex==2024.11.6", "regex")):
        if key not in t:
            t = t.rstrip("\n") + "\n" + line + "\n"
    return t


def patch_dockerfile(t: str) -> str:
    if "download.pytorch.org" in t:
        return t
    block = ("# CPU-only PyTorch (the default wheel pulls ~2 GB of CUDA libraries); model cache lives in /models\n"
             "RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu\n"
             "ENV HF_HOME=/models\n\n")
    if "COPY requirements.txt ." in t:
        return t.replace("COPY requirements.txt .", block + "COPY requirements.txt .", 1)
    todo.append("Dockerfile: install CPU torch before requirements and set ENV HF_HOME=/models")
    return t


def patch_compose(t: str) -> str:
    if "hf_cache" in t:
        return t
    t2 = t.replace("      - chroma_data:/app/chroma_db\n", "      - chroma_data:/app/chroma_db\n      - hf_cache:/models\n", 1)
    t2 = re.sub(r"(\nvolumes:\n(?:  \w+:\n)+)", r"\1  hf_cache:\n", t2, count=1)
    if "hf_cache:/models" not in t2 or t2.count("hf_cache") < 2:
        todo.append("docker-compose.yml: mount a `hf_cache` volume at /models (api service) and declare it under volumes:")
        return t
    return t2


ENV_BLOCK = """
# ---- Retrieval (Phase 2) ----
EMBEDDING_BACKEND=bge-m3     # bge-m3 | hash (tests only)
RERANKER_BACKEND=cross-encoder
TOP_K=5
CANDIDATE_K=30
RERANK_MIN_SCORE=0.15
HF_HOME=/models
"""


def patch_env(t: str) -> str:
    return t if "EMBEDDING_BACKEND" in t else t.rstrip("\n") + "\n" + ENV_BLOCK


MAKE_BLOCK = (
    "\n# ---- Phase 2: retrieval + RAG ----\n"
    "index:\n\tdocker compose exec api python -m retrieval.index\n\n"
    "reindex:\n\tdocker compose exec api python -m retrieval.index --rebuild\n\n"
    "# make search Q=\"PM-KISAN eligibility\" MODE=hybrid\n"
    "search:\n\tdocker compose exec api python -m retrieval.cli \"$(Q)\" --mode $(or $(MODE),hybrid_rerank)\n\n"
    "# make ask Q=\"சிறு விவசாயிகளுக்கு என்ன திட்டங்கள் உள்ளன?\"\n"
    "ask:\n\tdocker compose exec api python -m retrieval.cli \"$(Q)\" --ask\n\n"
    "test-rag:\n\tdocker compose exec -e EMBEDDING_BACKEND=hash -e RERANKER_BACKEND=none api pytest -q eval/test_rag.py\n"
)


def patch_makefile(t: str) -> str:
    return t if "retrieval.index" in t else t.rstrip("\n") + "\n" + MAKE_BLOCK


rw("config.py", patch_config)
rw("api/main.py", patch_main)
rw("requirements.txt", patch_requirements)
rw("Dockerfile", patch_dockerfile)
rw("docker-compose.yml", patch_compose)
rw(".env", patch_env)
rw(".env.example", patch_env)
rw("Makefile", patch_makefile)

if todo:
    print("\nManual steps needed:")
    for x in todo:
        print(" -", x)
else:
    print("\nAll patches applied.")
