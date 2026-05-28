"""Generate concise, recruiter-readable rationale for each ranking.

Deterministic and template-based so explanations are trustworthy and free.
An LLM could later polish phrasing, but the substance comes from the scores.
"""
from __future__ import annotations

from .schema import ScoredCandidate, JobDescription


def _pct(x: float) -> int:
    return int(round(x * 100))


def explain(sc: ScoredCandidate, jd: JobDescription) -> str:
    c = sc.candidate
    bd = sc.breakdown
    bits: list[str] = []

    strong = max(bd.as_dict(), key=lambda k: bd.as_dict()[k])
    label = {"semantic": "strong contextual fit", "skill": "strong skills match",
             "experience": "well-matched experience", "behavioral": "standout activity signals"}
    bits.append(f"{label[strong]} ({_pct(getattr(bd, strong))}%)")

    clean_must = [s.rstrip("~") for s in sc.matched_must]
    if clean_must:
        adj = [s for s in sc.matched_must if s.endswith("~")]
        txt = f"covers {len(clean_must)}/{len(clean_must) + len(sc.missing_must)} must-haves"
        if adj:
            txt += f" ({len(adj)} via adjacent skills)"
        bits.append(txt)
    if sc.missing_must:
        bits.append("gaps: " + ", ".join(s.rstrip('~') for s in sc.missing_must[:3]))

    if c.years_experience:
        bits.append(f"{c.years_experience:g}y exp")

    if "hidden_gem" in sc.flags:
        bits.append("HIDDEN GEM — high semantic + activity despite lighter keyword match")
    if "high_activity" in sc.flags:
        bits.append("very active recently")
    if "overqualified" in sc.flags:
        bits.append("may be overqualified")

    return "; ".join(bits) + "."
