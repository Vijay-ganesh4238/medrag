import re
from rank_bm25 import BM25Okapi


def tokenize_clinical(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def reciprocal_rank_fusion(
    ranked_lists: list[list[int]],
    k: int = 60,
    top_k: int | None = None,
) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in ranked_lists:
        for rank, doc_idx in enumerate(ranking, start=1):
            scores[doc_idx] = scores.get(doc_idx, 0.0) + (1.0 / (k + rank))

    fused = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return fused[:top_k] if top_k is not None else fused


class HybridRetriever:
    def __init__(self, texts: list[str], rrf_k: int = 60):
        self.texts = texts
        self.rrf_k = rrf_k
        tokenized = [tokenize_clinical(t) for t in texts]
        self.bm25 = BM25Okapi(tokenized) if tokenized else None

    def bm25_search(self, query: str, top_k: int = 10) -> list[int]:
        if not self.bm25:
            return []
        query_tokens = tokenize_clinical(query)
        if not query_tokens:
            return []
        scores = self.bm25.get_scores(query_tokens)
        positive = [(idx, float(score)) for idx, score in enumerate(scores) if score > 0.0]
        positive.sort(key=lambda item: (-item[1], item[0]))
        return [idx for idx, _ in positive[:top_k]]

    def fuse(
        self,
        query: str,
        vector_indices: list[int],
        top_k: int = 5,
        bm25_k: int = 10,
    ) -> list[int]:
        bm25_indices = self.bm25_search(query, top_k=bm25_k)
        fused = reciprocal_rank_fusion(
            [vector_indices, bm25_indices],
            k=self.rrf_k,
            top_k=top_k,
        )
        return [idx for idx, _ in fused]