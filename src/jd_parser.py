"""Turn a job description (structured dict or raw free text) into a
structured JobDescription. Rule-based and deterministic by default;
an optional LLM hook can override parsing when explicitly enabled.
"""
from __future__ import annotations

import re
from typing import Any

from .schema import JobDescription
from . import skills as skl

# Vocabulary used to detect skills mentioned in free text. Canonical names +
# aliases from the ontology, plus common skills not worth an ontology entry.
_EXTRA_SKILLS = {
    "java", "c++", "c#", "go", "golang", "rust", "ruby", "php", "scala", "kotlin",
    "django", "flask", "fastapi", "spring", "express", "angular", "vue", "next.js",
    "docker", "terraform", "ansible", "spark", "hadoop", "kafka", "airflow", "dbt",
    "mongodb", "redis", "elasticsearch", "snowflake", "bigquery", "tableau", "power bi",
    "pandas", "numpy", "scikit-learn", "sklearn", "huggingface", "langchain",
    "git", "linux", "graphql", "microservices", "agile", "scrum",
}


def _skill_vocabulary() -> dict[str, str]:
    """Map every searchable surface form -> canonical skill name."""
    vocab: dict[str, str] = {}
    for canon, aliases in skl._ALIASES.items():
        vocab[canon] = canon
        for a in aliases:
            vocab[a] = canon
    for s in _EXTRA_SKILLS:
        vocab[s] = skl.normalize(s)
    return vocab


_VOCAB = _skill_vocabulary()
# longest surface forms first so multi-word skills win over substrings
_VOCAB_FORMS = sorted(_VOCAB.keys(), key=len, reverse=True)

_YEARS_RE = re.compile(r"(\d+)\s*\+?\s*(?:-\s*(\d+)\s*)?(?:years?|yrs?)", re.I)
_SENIORITY = ["principal", "staff", "lead", "senior", "sr", "mid", "junior", "jr", "entry"]


def _find_skills(text: str) -> list[str]:
    low = " " + re.sub(r"[^a-z0-9+#.\s/-]", " ", text.lower()) + " "
    found: list[str] = []
    seen: set[str] = set()
    for form in _VOCAB_FORMS:
        # word-boundary-ish match; tolerate +, #, . in skill names
        pat = r"(?<![a-z0-9])" + re.escape(form) + r"(?![a-z0-9])"
        if re.search(pat, low):
            canon = _VOCAB[form]
            if canon not in seen:
                seen.add(canon)
                found.append(canon)
    return found


def _split_sections(text: str) -> tuple[str, str]:
    """Best-effort split into (must-have region, nice-to-have region)."""
    nice_markers = r"(nice[ -]to[ -]have|preferred|bonus|plus|good to have|desirable|a plus)"
    m = re.search(nice_markers, text, re.I)
    if m:
        return text[: m.start()], text[m.start():]
    return text, ""


def _extract_years(text: str) -> tuple[float, float | None]:
    m = _YEARS_RE.search(text)
    if not m:
        return 0.0, None
    lo = float(m.group(1))
    hi = float(m.group(2)) if m.group(2) else None
    return lo, hi


def _extract_seniority(text: str) -> str:
    low = text.lower()
    for s in _SENIORITY:
        if re.search(r"(?<![a-z])" + re.escape(s) + r"(?![a-z])", low):
            return {"sr": "senior", "jr": "junior"}.get(s, s)
    return ""


def _extract_title(text: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if line:
            return line[:120]
    return ""


def parse_text(raw: str) -> JobDescription:
    must_region, nice_region = _split_sections(raw)
    must = _find_skills(must_region)
    nice = [s for s in _find_skills(nice_region) if s not in set(must)]
    lo, hi = _extract_years(raw)
    return JobDescription(
        raw_text=raw,
        title=_extract_title(raw),
        must_have_skills=must,
        nice_to_have_skills=nice,
        min_years=lo,
        max_years=hi,
        seniority=_extract_seniority(raw),
        remote_ok=bool(re.search(r"remote", raw, re.I)),
        responsibilities=[],
    )


def parse_dict(d: dict[str, Any]) -> JobDescription:
    """Parse a pre-structured JD; fill gaps from raw_text if present."""
    jd = JobDescription(
        raw_text=d.get("raw_text", ""),
        title=d.get("title", ""),
        must_have_skills=skl.normalize_all(d.get("must_have_skills", [])),
        nice_to_have_skills=skl.normalize_all(d.get("nice_to_have_skills", [])),
        min_years=float(d.get("min_years", 0) or 0),
        max_years=(float(d["max_years"]) if d.get("max_years") not in (None, "") else None),
        seniority=d.get("seniority", ""),
        location=d.get("location", ""),
        remote_ok=bool(d.get("remote_ok", True)),
        responsibilities=d.get("responsibilities", []),
    )
    if jd.raw_text and not jd.must_have_skills:
        derived = parse_text(jd.raw_text)
        jd.must_have_skills = derived.must_have_skills
        jd.nice_to_have_skills = jd.nice_to_have_skills or derived.nice_to_have_skills
        jd.min_years = jd.min_years or derived.min_years
        jd.seniority = jd.seniority or derived.seniority
    return jd


def parse(source: Any) -> JobDescription:
    """Accept a JobDescription, a dict, or a raw string."""
    if isinstance(source, JobDescription):
        return source
    if isinstance(source, dict):
        return parse_dict(source)
    return parse_text(str(source))
