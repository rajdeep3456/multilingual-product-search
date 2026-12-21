"""Rankers share search(query, k) and return product IDs and raw scores."""
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Protocol

from src.data.pipeline import tokens


@dataclass(frozen=True)
class Hit:
    product_id: str
    score: float


class Ranker(Protocol):
    def search(self, query: str, k: int) -> list[Hit]: ...


def ranked(scores: dict[str, float], k: int) -> list[Hit]:
    return [Hit(pid, float(score)) for pid, score in
            sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]]


class BM25:
    def __init__(self, products: list[dict], k1: float = 1.2, b: float = 0.75):
        self.postings = defaultdict(list)
        lengths = []
        for product in products:
            terms = tokens(product["text"])
            lengths.append(len(terms))
            for term, frequency in Counter(terms).items():
                self.postings[term].append((product["id"], frequency, len(terms)))
        self.n = len(products)
        self.average = sum(lengths) / self.n if self.n and any(lengths) else 1
        self.k1, self.b = k1, b

    def search(self, query: str, k: int) -> list[Hit]:
        scores = defaultdict(float)
        for term, weight in Counter(tokens(query)).items():
            postings = self.postings.get(term, ())
            idf = math.log1p((self.n - len(postings) + 0.5) / (len(postings) + 0.5))
            for pid, tf, length in postings:
                denominator = tf + self.k1 * (1 - self.b + self.b * length / self.average)
                scores[pid] += weight * idf * tf * (self.k1 + 1) / denominator
        return ranked(scores, k)


class Tfidf:
    def __init__(self, products: list[dict]):
        import numpy as np
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.ids = [p["id"] for p in products]
        self.vectorizer = TfidfVectorizer(analyzer=tokens, dtype=np.float32)
        self.matrix = self.vectorizer.fit_transform(p["text"] for p in products)

    def search(self, query: str, k: int) -> list[Hit]:
        vector = self.vectorizer.transform([query])
        scores = (self.matrix @ vector.T).tocoo()
        return ranked({self.ids[i]: score for i, score in zip(scores.row, scores.data) if score > 0}, k)


def reciprocal_rank_fusion(lists: list[list[Hit]], k: int, constant: int = 60) -> list[Hit]:
    if constant < 0:
        raise ValueError("constant must be nonnegative")
    scores = defaultdict(float)
    for hits in lists:
        seen = set()
        for position, hit in enumerate(hits, 1):
            if hit.product_id not in seen:
                scores[hit.product_id] += 1 / (constant + position)
                seen.add(hit.product_id)
    return ranked(scores, k)


class Hybrid:
    def __init__(self, lexical: Ranker, dense: Ranker, depth: int, constant: int):
        self.lexical, self.dense, self.depth, self.constant = lexical, dense, depth, constant

    def search(self, query: str, k: int) -> list[Hit]:
        depth = max(self.depth, k)
        return reciprocal_rank_fusion([self.lexical.search(query, depth), self.dense.search(query, depth)],
                                      k, self.constant)


class Reranker:
    def __init__(self, base: Ranker, products: list[dict], model: str, depth: int, device: str,
                 revision: str | None = None, scorer=None):
        self.base, self.depth = base, depth
        self.text = {p["id"]: p["text"] for p in products}
        if scorer is None:
            from sentence_transformers import CrossEncoder

            scorer = CrossEncoder(model, device=device, max_length=256, revision=revision)
        self.scorer = scorer

    def search(self, query: str, k: int) -> list[Hit]:
        hits = self.base.search(query, max(self.depth, k))
        head, tail = hits[:self.depth], hits[self.depth:]
        if not head:
            return []
        scores = self.scorer.predict([(query, self.text[hit.product_id]) for hit in head],
                                     show_progress_bar=False)
        return (ranked(dict(zip([hit.product_id for hit in head], scores)), len(head)) + tail)[:k]
