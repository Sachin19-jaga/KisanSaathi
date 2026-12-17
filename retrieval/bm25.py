from rank_bm25 import BM25Okapi

from retrieval.tokenize import tokenize


class BM25Index:
    def __init__(self, chunks: dict[str, dict]):
        self.ids = list(chunks)
        self.index = BM25Okapi([tokenize(f"{chunks[i].get('title', '')} {chunks[i]['text']}") for i in self.ids])

    def search(self, query: str, k: int = 30) -> list[tuple[str, float]]:
        toks = tokenize(query)
        if not toks:
            return []
        scores = self.index.get_scores(toks)
        top = scores.argsort()[::-1][:k]
        return [(self.ids[i], float(scores[i])) for i in top if scores[i] > 0]
