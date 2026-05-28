"""Component scorers and weighted aggregation.

Four signals combine into a final score, each in [0,1] and individually
inspectable for explainability:
  - semantic   : dense JD<->profile similarity (computed in ranker, passed in)
  - skill      : must/nice coverage with partial credit for adjacent skills
  - experience : years + seniority fit, penalizing both under- and over-shoot
  - behavioral : activity/engagement signals (the 'beyond keywords' edge)
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .schema import Candidate, JobDescription, ScoreBreakdown
from . import skills as skl


@dataclass
class ScoringConfig:
    weights: dict[str, float] = field(default_factory=lambda: {
        "semantic": 0.35, "skill": 0.30, "experience": 0.15, "behavioral": 0.20,
    })
    related_skill_credit: float = 0.5      # partial credit when only an adjacent skill is held
    nice_to_have_bonus: float = 0.15       # max contribution of nice-to-haves to skill score
    overqualified_penalty: float = 0.15    # max penalty when years far exceed max_years
    behavioral_weights: dict[str, float] = field(default_factory=lambda: {
        "recency": 0.20, "contributions": 0.20, "projects": 0.15, "open_source": 0.08,
        "certifications": 0.07, "tenure": 0.12, "endorsements": 0.08, "responsiveness": 0.10,
    })
    # hidden-gem thresholds: strong semantic + activity, under-keyworded but
    # still relevant (skill within a band, not an outright non-match).
    gem_semantic_min: float = 0.58
    gem_behavioral_min: float = 0.60
    gem_skill_min: float = 0.40
    gem_skill_max: float = 0.70

    def norm_weights(self) -> dict[str, float]:
        total = sum(self.weights.values()) or 1.0
        return {k: v / total for k, v in self.weights.items()}


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def skill_score(jd: JobDescription, c: Candidate, cfg: ScoringConfig):
    cand = set(skl.normalize_all(c.skills))
    cand_related: set[str] = set()
    for s in cand:
        cand_related |= skl.related(s)

    must = skl.normalize_all(jd.must_have_skills)
    matched_must, missing_must = [], []
    cov = 0.0
    for s in must:
        if s in cand:
            cov += 1.0
            matched_must.append(s)
        elif s in cand_related or (skl.related(s) & cand):
            cov += cfg.related_skill_credit
            matched_must.append(s + "~")   # ~ marks adjacent-credit match
        else:
            missing_must.append(s)
    must_cov = cov / len(must) if must else 1.0

    nice = skl.normalize_all(jd.nice_to_have_skills)
    matched_nice = [s for s in nice if s in cand]
    nice_cov = (len(matched_nice) / len(nice)) if nice else 0.0

    score = _clip01(must_cov + cfg.nice_to_have_bonus * nice_cov)
    return score, matched_must, missing_must, matched_nice


def experience_score(jd: JobDescription, c: Candidate, cfg: ScoringConfig):
    y = c.years_experience
    lo = jd.min_years or 0.0
    hi = jd.max_years
    flags: list[str] = []

    if y >= lo:
        base = 1.0
    elif lo > 0:
        base = _clip01(y / lo)          # ramp up toward the minimum
    else:
        base = 1.0

    if hi is not None and y > hi:
        over = y - hi
        base -= min(cfg.overqualified_penalty, 0.03 * over)
        if over >= 3:
            flags.append("overqualified")

    # seniority alignment nudge
    order = {"entry": 0, "junior": 1, "mid": 2, "senior": 3, "lead": 4, "staff": 4, "principal": 5}
    js, cs = order.get(jd.seniority.lower()), order.get(c.seniority.lower())
    if js is not None and cs is not None:
        gap = abs(js - cs)
        base -= 0.07 * gap
    return _clip01(base), flags


def behavioral_score(c: Candidate, cfg: ScoringConfig):
    a = c.activity
    bw = cfg.behavioral_weights
    parts = {
        "recency": _clip01(1.0 - a.last_active_days_ago / 365.0),
        "contributions": _clip01(a.contributions_last_year / 200.0),
        "projects": _clip01(a.projects_shipped / 10.0),
        "open_source": 1.0 if a.open_source else 0.0,
        "certifications": _clip01(a.certifications_last_2y / 3.0),
        "tenure": _tenure_quality(a.avg_tenure_months, a.job_switches),
        "endorsements": _clip01(a.endorsements / 50.0),
        "responsiveness": _clip01(a.response_rate),
    }
    total = sum(bw.values()) or 1.0
    score = sum(parts[k] * bw[k] for k in bw) / total
    return _clip01(score), parts


def _tenure_quality(avg_months: float, switches: int) -> float:
    """Reward stable-but-mobile careers; penalize chronic hopping and stagnation."""
    if avg_months <= 0:
        return 0.0
    # peak quality around 18-48 months average tenure
    if avg_months < 12:
        base = avg_months / 12.0 * 0.6
    elif avg_months <= 48:
        base = 1.0
    else:
        base = max(0.6, 1.0 - (avg_months - 48) / 120.0)
    if switches >= 6:
        base -= 0.2
    return _clip01(base)


def aggregate(semantic: float, skill: float, experience: float, behavioral: float,
              cfg: ScoringConfig) -> tuple[float, ScoreBreakdown]:
    w = cfg.norm_weights()
    final = (w["semantic"] * semantic + w["skill"] * skill +
             w["experience"] * experience + w["behavioral"] * behavioral)
    return final, ScoreBreakdown(semantic, skill, experience, behavioral)


def detect_flags(bd: ScoreBreakdown, cfg: ScoringConfig) -> list[str]:
    flags: list[str] = []
    if (bd.semantic >= cfg.gem_semantic_min and bd.behavioral >= cfg.gem_behavioral_min
            and cfg.gem_skill_min <= bd.skill <= cfg.gem_skill_max):
        flags.append("hidden_gem")
    if bd.behavioral >= 0.8:
        flags.append("high_activity")
    return flags
