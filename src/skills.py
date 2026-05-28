"""Skill normalization and a light ontology for semantic bridging.

Maps aliases to canonical skill names and tracks related skills so a
candidate gets partial credit for adjacent expertise (e.g. PyTorch ~ ML).
This is what lets matching go 'beyond keywords' cheaply and offline.
"""
from __future__ import annotations

import re

# canonical -> list of aliases (all lowercased)
_ALIASES: dict[str, list[str]] = {
    "python": ["py"],
    "javascript": ["js", "ecmascript"],
    "typescript": ["ts"],
    "machine learning": ["ml", "machinelearning"],
    "deep learning": ["dl"],
    "natural language processing": ["nlp"],
    "computer vision": ["cv", "vision"],
    "kubernetes": ["k8s"],
    "amazon web services": ["aws"],
    "google cloud platform": ["gcp"],
    "microsoft azure": ["azure"],
    "postgresql": ["postgres", "psql"],
    "react": ["reactjs", "react.js"],
    "node.js": ["node", "nodejs"],
    "rest api": ["rest", "restful", "api"],
    "ci/cd": ["cicd", "continuous integration", "continuous delivery"],
    "pytorch": ["torch"],
    "tensorflow": ["tf", "keras"],
    "sql": ["t-sql", "mysql query"],
    "data engineering": ["etl", "elt", "data pipelines"],
    "llm": ["large language model", "large language models", "gpt", "transformers"],
}

# canonical -> related canonical skills (bidirectional credit, partial weight)
_RELATED: dict[str, list[str]] = {
    "machine learning": ["deep learning", "pytorch", "tensorflow", "python", "llm",
                          "natural language processing", "computer vision"],
    "deep learning": ["machine learning", "pytorch", "tensorflow", "computer vision",
                       "natural language processing"],
    "natural language processing": ["machine learning", "deep learning", "llm", "python"],
    "llm": ["natural language processing", "machine learning", "pytorch", "tensorflow"],
    "pytorch": ["tensorflow", "deep learning", "machine learning"],
    "tensorflow": ["pytorch", "deep learning", "machine learning"],
    "data engineering": ["sql", "python", "data engineering"],
    "react": ["javascript", "typescript", "node.js"],
    "node.js": ["javascript", "typescript", "rest api"],
    "kubernetes": ["docker", "ci/cd", "amazon web services"],
    "docker": ["kubernetes", "ci/cd"],
    "amazon web services": ["google cloud platform", "microsoft azure", "kubernetes"],
}

# build reverse alias lookup once
_ALIAS_TO_CANON: dict[str, str] = {}
for _canon, _al in _ALIASES.items():
    _ALIAS_TO_CANON[_canon] = _canon
    for a in _al:
        _ALIAS_TO_CANON[a] = _canon


def normalize(skill: str) -> str:
    """Lowercase, strip, collapse whitespace, resolve alias to canonical."""
    s = re.sub(r"\s+", " ", skill.strip().lower())
    s = s.strip(" .,;/")
    return _ALIAS_TO_CANON.get(s, s)


def normalize_all(skills: list[str]) -> list[str]:
    seen: dict[str, None] = {}
    for s in skills:
        n = normalize(s)
        if n:
            seen.setdefault(n, None)
    return list(seen.keys())


def related(skill: str) -> set[str]:
    """Canonical skills considered adjacent to the given (already-normalized) skill."""
    return set(_RELATED.get(normalize(skill), []))


def expand_for_embedding(skills: list[str]) -> list[str]:
    """Expand a skill list with canonical names + related skills.

    Used to enrich text before embedding so a profile saying 'PyTorch'
    also surfaces 'machine learning', narrowing the keyword gap.
    """
    out: list[str] = []
    for s in skills:
        n = normalize(s)
        out.append(n)
        out.extend(_RELATED.get(n, []))
    # dedupe, keep order
    seen: dict[str, None] = {}
    for s in out:
        seen.setdefault(s, None)
    return list(seen.keys())
