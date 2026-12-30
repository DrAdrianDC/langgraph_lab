"""Local ranking components; all methods return the original evidence objects."""

import math
import re
from collections import Counter, defaultdict
from heapq import nlargest
from itertools import zip_longest

from src.schemas import Evidence

_STOP = frozenset("a an the to of for on at and or in what when which was were did how with is".split())


def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.casefold()) if t not in _STOP]


class BM25:
    """Okapi with positive IDF and sparse postings over the same chunks as dense search."""

    def __init__(self, chunks: list[Evidence], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.postings = defaultdict(list)
        lengths = []
        for i, chunk in enumerate(chunks):
            counts = Counter(tokens(chunk.text))
            lengths.append(counts.total())
            for word, frequency in counts.items():
                self.postings[word].append((i, frequency))
        avg = sum(lengths) / max(len(lengths), 1) or 1
        self.norm = [k1 * (1 - b + b * length / avg) for length in lengths]
        self.k1 = k1

    def search(self, query: str, limit: int) -> list[Evidence]:
        scores = defaultdict(float)
        for word in dict.fromkeys(tokens(query)):
            postings = self.postings.get(word, ())
            idf = math.log1p((len(self.chunks) - len(postings) + 0.5) / (len(postings) + 0.5))
            for i, tf in postings:
                scores[i] += idf * tf * (self.k1 + 1) / (tf + self.norm[i])
        return [self.chunks[i] for i in nlargest(limit, scores, key=scores.get)]


def fuse(rankings: list[list[Evidence]], limit: int, constant: int = 60) -> list[Evidence]:
    """Reciprocal rank fusion: do not compare raw lexical and cosine scores."""
    scores = defaultdict(float)
    lookup = {}
    for hits in rankings:
        seen = set()
        for rank, hit in enumerate(hits, 1):
            key = hit.chunk_id
            if key not in seen:
                seen.add(key)
                lookup[key] = hit
                scores[key] += 1 / (constant + rank)
    return [lookup[key] for key in nlargest(limit, scores, key=scores.get)]


def rerank(model, query: str, hits: list[Evidence], limit: int) -> list[Evidence]:
    if not hits:
        return []
    scores = model.predict([(query, hit.text) for hit in hits], show_progress_bar=False)
    ordered = sorted(zip(scores, hits, strict=True), key=lambda item: item[0], reverse=True)
    return [hit for _, hit in ordered[:limit]]


def interleave(rankings: list[list[Evidence]], limit: int) -> list[Evidence]:
    """Reserve room for both sides of a comparison without raising the evidence budget."""
    unique = {}
    for group in zip_longest(*rankings):
        for hit in group:
            if hit is not None:
                unique.setdefault(hit.chunk_id, hit)
            if len(unique) == limit:
                return list(unique.values())
    return list(unique.values())
