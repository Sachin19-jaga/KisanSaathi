"""Embedding backends. Production: BAAI/bge-m3 (multilingual, handles Tamil + English).
`hash` is a dependency-free fake used only by tests / CI (no model download)."""
import hashlib
import threading

import numpy as np

from config import get_settings

_lock = threading.Lock()
_embedder = None


class BGEM3:
    def __init__(self, name: str):
        from sentence_transformers import SentenceTransformer  # heavy import, keep lazy

        self.model = SentenceTransformer(name)
        self.model.max_seq_length = 512

    def encode(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        return self.model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True,
            show_progress_bar=len(texts) > 64, convert_to_numpy=True,
        )


class HashEmbedder:
    """Character 3-gram hashing -> 384-d unit vectors. For tests only."""

    dim = 384

    def encode(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            t = f"  {t.lower()}  "
            for j in range(len(t) - 2):
                h = int(hashlib.md5(t[j : j + 3].encode("utf-8")).hexdigest()[:8], 16)
                out[i, h % self.dim] += 1.0
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out


def get_embedder():
    global _embedder
    with _lock:
        if _embedder is None:
            s = get_settings()
            _embedder = HashEmbedder() if s.embedding_backend == "hash" else BGEM3(s.embedding_model)
        return _embedder


def embed_texts(texts: list[str]) -> np.ndarray:
    return get_embedder().encode(texts)


def embed_query(q: str) -> list[float]:
    return get_embedder().encode([q])[0].tolist()
