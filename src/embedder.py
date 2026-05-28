"""Text embedding backends behind one interface.

Default backend is a pure-numpy hashing TF-IDF embedder: zero heavy deps,
fully offline, deterministic, fast. It expands skill tokens via the ontology
so semantic-adjacent terms land near each other.

An optional sentence-transformers backend gives true dense semantics when
torch wheels are available for the running Python; selected via config.
"""
from __future__ import annotations

import math
import re
from typing import Sequence

import numpy as np

from . import skills as skl

_TOKEN_RE = re.compile(r"[a-z0-9+#.]+")


def _tokenize(text: str) -> list[str]:
    text = text.lower()
    words = _TOKEN_RE.findall(text)
    words = [w for w in words if len(w) > 1 or w.isdigit()]
    toks: list[str] = list(words)
    # word bigrams capture short phrases ("machine learning")
    toks += [f"{a}_{b}" for a, b in zip(words, words[1:])]
    # ontology expansion: surface related skills as extra tokens
    for w in words:
        rel = skl._RELATED.get(skl.normalize(w))
        if rel:
            toks.extend(t.replace(" ", "_") for t in rel)
    return toks


class Embedder:
    def fit(self, corpus: Sequence[str]) -> "Embedder":
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError


class HashingTfidfEmbedder(Embedder):
    def __init__(self, dim: int = 4096, seed: int = 17):
        self.dim = dim
        self.seed = seed
        self.idf: dict[int, float] = {}
        self._n_docs = 0

    def _hash(self, token: str) -> tuple[int, int]:
        h = hash((self.seed, token)) & 0xFFFFFFFF
        idx = h % self.dim
        sign = 1 if (h >> 31) & 1 else -1
        return idx, sign

    def fit(self, corpus: Sequence[str]) -> "HashingTfidfEmbedder":
        df: dict[int, int] = {}
        self._n_docs = len(corpus)
        for text in corpus:
            seen: set[int] = set()
            for tok in _tokenize(text):
                idx, _ = self._hash(tok)
                if idx not in seen:
                    seen.add(idx)
                    df[idx] = df.get(idx, 0) + 1
        n = max(self._n_docs, 1)
        self.idf = {idx: math.log((n + 1) / (c + 1)) + 1.0 for idx, c in df.items()}
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for r, text in enumerate(texts):
            counts: dict[int, float] = {}
            signs: dict[int, int] = {}
            for tok in _tokenize(text):
                idx, sign = self._hash(tok)
                counts[idx] = counts.get(idx, 0.0) + 1.0
                signs[idx] = sign
            for idx, tf in counts.items():
                w = (1.0 + math.log(tf)) * self.idf.get(idx, 1.0)
                out[r, idx] = signs[idx] * w
        # L2 normalize rows
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class SentenceTransformerEmbedder(Embedder):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # lazy
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vecs = self.model.encode(list(texts), normalize_embeddings=True)
        return np.asarray(vecs, dtype=np.float32)


def get_embedder(backend: str = "hashing", **kwargs) -> Embedder:
    backend = (backend or "hashing").lower()
    if backend in ("st", "sentence-transformers", "transformer"):
        try:
            return SentenceTransformerEmbedder(kwargs.get("model_name", "all-MiniLM-L6-v2"))
        except Exception as e:  # missing torch/model -> fall back, don't crash a demo
            print(f"[embedder] sentence-transformers unavailable ({e}); "
                  f"falling back to hashing backend.")
    return HashingTfidfEmbedder(dim=int(kwargs.get("dim", 4096)))


def cosine_matrix(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity of one query vector against rows of matrix.

    Inputs are expected L2-normalized; falls back to safe division otherwise.
    """
    q = query.reshape(-1)
    qn = np.linalg.norm(q) or 1.0
    mn = np.linalg.norm(matrix, axis=1)
    mn[mn == 0] = 1.0
    return (matrix @ q) / (mn * qn)
