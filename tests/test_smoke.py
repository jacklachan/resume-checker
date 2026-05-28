"""Smoke + behavioral tests. Run: python -m pytest -q  (or python tests/test_smoke.py)"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import jd_parser, io_utils
from src.ranker import Ranker
from src.scorer import ScoringConfig
from src import skills as skl


ROOT = Path(__file__).resolve().parents[1]


def _ranker():
    cands = io_utils.load_candidates(ROOT / "data" / "candidates.json")
    return Ranker(cfg=ScoringConfig(), backend="hashing").build_index(cands), cands


def test_jd_text_parsing():
    jd = jd_parser.parse((ROOT / "data" / "sample_jd.txt").read_text(encoding="utf-8"))
    assert "python" in jd.must_have_skills
    assert "pytorch" in jd.must_have_skills
    assert jd.min_years == 4


def test_skill_normalization():
    assert skl.normalize("ML") == "machine learning"
    assert skl.normalize("k8s") == "kubernetes"
    assert "machine learning" in skl.expand_for_embedding(["pytorch"])


def test_ranking_runs_and_orders():
    ranker, _ = _ranker()
    res = ranker.rank(io_utils.load_jd(ROOT / "data" / "sample_jd.json"), top_k=10)
    sl = res["shortlist"]
    assert len(sl) == 10
    scores = [r["final_score"] for r in sl]
    assert scores == sorted(scores, reverse=True)
    assert res["stats"]["elapsed_ms"] < 1000


def test_perfect_match_beats_keyword_stuffer():
    """Aisha (real signals) must outrank Rajat (all keywords, zero activity)."""
    ranker, _ = _ranker()
    res = ranker.rank(io_utils.load_jd(ROOT / "data" / "sample_jd.json"), top_k=50)
    rank = {r["id"]: r["rank"] for r in res["shortlist"]}
    assert rank["C900"] < rank["C902"]


def test_hidden_gem_flagged():
    ranker, _ = _ranker()
    res = ranker.rank(io_utils.load_jd(ROOT / "data" / "sample_jd.json"), top_k=50)
    tenzin = next(r for r in res["shortlist"] if r["id"] == "C901")
    assert "hidden_gem" in tenzin["flags"]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all smoke tests passed")
