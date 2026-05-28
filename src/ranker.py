"""Orchestrates the full pipeline: parse JD -> embed -> retrieve -> rerank.

Embeddings over the candidate pool are precomputed once (offline-friendly).
At query time only the JD is embedded; cosine retrieval narrows the pool,
then the weighted multi-signal reranker produces the final shortlist.
"""
from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np

from .schema import Candidate, JobDescription, ScoredCandidate
from . import jd_parser, scorer, explain
from .embedder import Embedder, get_embedder, cosine_matrix
from . import skills as skl


class CandidateIndex:
    """Holds candidates and their precomputed profile embeddings."""

    def __init__(self, candidates: Sequence[Candidate], embedder: Embedder):
        self.candidates = list(candidates)
        self.embedder = embedder
        texts = [self._enriched_text(c) for c in self.candidates]
        self.embedder.fit(texts)
        self.matrix = self.embedder.encode(texts)  # (N, dim), L2-normalized

    @staticmethod
    def _enriched_text(c: Candidate) -> str:
        # enrich skills with ontology expansion so adjacency is embedded
        expanded = " ".join(skl.expand_for_embedding(c.skills))
        return c.profile_text() + ". " + expanded


class Ranker:
    def __init__(self, cfg: scorer.ScoringConfig | None = None,
                 backend: str = "hashing", **embed_kwargs):
        self.cfg = cfg or scorer.ScoringConfig()
        self.embedder = get_embedder(backend, **embed_kwargs)
        self.index: CandidateIndex | None = None

    def build_index(self, candidates: Sequence[Candidate]) -> "Ranker":
        self.index = CandidateIndex(candidates, self.embedder)
        return self

    def rank(self, job: Any, top_k: int = 10, retrieve_k: int | None = None) -> dict[str, Any]:
        if self.index is None:
            raise RuntimeError("call build_index() before rank()")
        t0 = time.perf_counter()
        jd: JobDescription = jd_parser.parse(job)

        # 1. semantic retrieval over precomputed matrix
        jd_vec = self.embedder.encode([jd.jd_text()])[0]
        sims = cosine_matrix(jd_vec, self.index.matrix)  # cosine in [-1,1]
        sem = (sims + 1.0) / 2.0                          # -> [0,1]

        n = len(self.index.candidates)
        retrieve_k = retrieve_k or n
        cand_idx = np.argsort(-sims)[:retrieve_k]         # narrow pool for rerank

        # 2. multi-signal rerank
        scored: list[ScoredCandidate] = []
        for i in cand_idx:
            c = self.index.candidates[i]
            sk, m_must, miss_must, m_nice = scorer.skill_score(jd, c, self.cfg)
            ex, ex_flags = scorer.experience_score(jd, c, self.cfg)
            bh, _ = scorer.behavioral_score(c, self.cfg)
            final, bd = scorer.aggregate(float(sem[i]), sk, ex, bh, self.cfg)
            flags = scorer.detect_flags(bd, self.cfg) + ex_flags
            sc = ScoredCandidate(candidate=c, final_score=final, breakdown=bd,
                                 matched_must=m_must, missing_must=miss_must,
                                 matched_nice=m_nice, flags=flags)
            sc.explanation = explain.explain(sc, jd)
            scored.append(sc)

        scored.sort(key=lambda s: s.final_score, reverse=True)
        for rank, sc in enumerate(scored, 1):
            sc.rank = rank
        shortlist = scored[:top_k]
        # hidden gems anywhere in the pool, surfaced even if below the cutoff
        gems = [s for s in scored if "hidden_gem" in s.flags and s.rank > top_k][:5]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "job": {
                "title": jd.title,
                "must_have_skills": jd.must_have_skills,
                "nice_to_have_skills": jd.nice_to_have_skills,
                "min_years": jd.min_years,
                "max_years": jd.max_years,
                "seniority": jd.seniority,
            },
            "shortlist": [s.to_output() for s in shortlist],
            "hidden_gems": [s.to_output() for s in gems],
            "stats": {
                "candidates_scored": len(scored),
                "returned": len(shortlist),
                "elapsed_ms": round(elapsed_ms, 2),
                "embedder": type(self.embedder).__name__,
            },
            "_scored": shortlist,  # objects for CLI table rendering
        }
