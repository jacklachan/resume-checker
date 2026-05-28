"""Core data structures for candidates, jobs, and scored results."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class ActivitySignals:
    """Behavioral / activity metadata — the 'beyond keywords' differentiator."""
    last_active_days_ago: int = 9999      # recency of any professional activity
    contributions_last_year: int = 0      # commits, PRs, posts, shipped projects
    projects_shipped: int = 0             # finished, real-world deliverables
    open_source: bool = False
    certifications_last_2y: int = 0       # recent upskilling
    avg_tenure_months: float = 0.0        # job stability
    job_switches: int = 0                 # mobility / churn signal
    endorsements: int = 0                 # peer validation
    response_rate: float = 0.0            # 0..1, recruiter outreach responsiveness

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "ActivitySignals":
        if not d:
            return cls()
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**known)


@dataclass
class Candidate:
    id: str
    name: str
    title: str = ""
    summary: str = ""                     # free-text bio / self-description
    skills: list[str] = field(default_factory=list)
    years_experience: float = 0.0
    seniority: str = ""                    # junior|mid|senior|lead|principal (free text ok)
    location: str = ""
    remote_ok: bool = True
    education: str = ""
    past_roles: list[str] = field(default_factory=list)
    industries: list[str] = field(default_factory=list)
    activity: ActivitySignals = field(default_factory=ActivitySignals)

    def profile_text(self) -> str:
        """Concatenated free text used for semantic embedding."""
        parts = [
            self.title,
            self.summary,
            " ".join(self.skills),
            " ".join(self.past_roles),
            " ".join(self.industries),
            self.education,
            self.seniority,
        ]
        return ". ".join(p for p in parts if p)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Candidate":
        d = dict(d)
        d["activity"] = ActivitySignals.from_dict(d.get("activity"))
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**known)


@dataclass
class JobDescription:
    raw_text: str = ""
    title: str = ""
    must_have_skills: list[str] = field(default_factory=list)
    nice_to_have_skills: list[str] = field(default_factory=list)
    min_years: float = 0.0
    max_years: float | None = None
    seniority: str = ""
    location: str = ""
    remote_ok: bool = True
    responsibilities: list[str] = field(default_factory=list)

    def jd_text(self) -> str:
        parts = [
            self.title,
            self.raw_text,
            " ".join(self.must_have_skills),
            " ".join(self.nice_to_have_skills),
            " ".join(self.responsibilities),
        ]
        return ". ".join(p for p in parts if p)


@dataclass
class ScoreBreakdown:
    semantic: float = 0.0
    skill: float = 0.0
    experience: float = 0.0
    behavioral: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return {k: round(v, 4) for k, v in asdict(self).items()}


@dataclass
class ScoredCandidate:
    candidate: Candidate
    final_score: float
    breakdown: ScoreBreakdown
    matched_must: list[str] = field(default_factory=list)
    missing_must: list[str] = field(default_factory=list)
    matched_nice: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)   # e.g. "hidden_gem", "overqualified"
    explanation: str = ""
    rank: int = 0

    def to_output(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "id": self.candidate.id,
            "name": self.candidate.name,
            "title": self.candidate.title,
            "final_score": round(self.final_score, 4),
            "breakdown": self.breakdown.as_dict(),
            "matched_must_have": self.matched_must,
            "missing_must_have": self.missing_must,
            "matched_nice_to_have": self.matched_nice,
            "flags": self.flags,
            "explanation": self.explanation,
            "years_experience": self.candidate.years_experience,
            "seniority": self.candidate.seniority,
        }
