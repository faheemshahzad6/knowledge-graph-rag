"""Vector search over passages with an open embedding model."""

import math
import re
from collections import Counter

import numpy as np

from .corpus import Passage

EMBED_ID = "BAAI/bge-small-en-v1.5"
EMBED_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class VectorIndex:
    def __init__(self, passages: list[Passage], device: str = "cpu"):
        from sentence_transformers import SentenceTransformer

        self.passages = passages
        self.model = SentenceTransformer(EMBED_ID, revision=EMBED_REVISION, device=device)
        self.emb = self.model.encode([p.text for p in passages], normalize_embeddings=True,
                                     batch_size=32, convert_to_numpy=True)

    def search(self, query: str, k: int, allowed: set[str] | None = None) -> list[Passage]:
        q = self.model.encode([QUERY_PREFIX + query], normalize_embeddings=True, convert_to_numpy=True)[0]
        scores = self.emb @ q
        order = np.argsort(-scores)
        out = []
        for i in order:
            p = self.passages[int(i)]
            if allowed is None or p.id in allowed:
                out.append(p)
                if len(out) == k:
                    break
        return out


def tokens(text: str) -> list[str]:
    # Keeps identifiers such as fc-2024-068 and vh-220 as single tokens.
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


class BM25:
    def __init__(self, passages: list[Passage], k1: float = 1.5, b: float = 0.75):
        self.passages = passages
        self.docs = [Counter(tokens(p.text)) for p in passages]
        self.lens = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avg = self.lens.mean()
        df = Counter(t for d in self.docs for t in d)
        n = len(passages)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.docs))
        for t in set(tokens(query)):
            if t not in self.idf:
                continue
            tf = np.array([d.get(t, 0) for d in self.docs], dtype=float)
            out += self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.lens / self.avg))
        return out


def hybrid_search(index: VectorIndex, bm25: BM25, query: str, k: int, depth: int = 50,
                  rrf_k: int = 60) -> list[Passage]:
    """Reciprocal rank fusion of keyword (BM25) and vector rankings."""
    q = index.model.encode([QUERY_PREFIX + query], normalize_embeddings=True, convert_to_numpy=True)[0]
    fused: dict[int, float] = {}
    for scores in (index.emb @ q, bm25.scores(query)):
        for rank, i in enumerate(np.argsort(-scores)[:depth]):
            fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (rrf_k + rank + 1)
    best = sorted(fused, key=lambda i: -fused[i])[:k]
    return [index.passages[i] for i in best]
