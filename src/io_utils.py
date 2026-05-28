"""Load inputs (candidates, JD, config) and write ranked output as JSON + CSV."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .schema import Candidate
from .scorer import ScoringConfig


def load_candidates(path: str | Path) -> list[Candidate]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "candidates" in data:
        data = data["candidates"]
    return [Candidate.from_dict(d) for d in data]


def load_jd(path: str | Path) -> Any:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        return json.loads(text)
    return text


def load_config(path: str | Path | None) -> ScoringConfig:
    if not path:
        return ScoringConfig()
    p = Path(path)
    if not p.exists():
        return ScoringConfig()
    raw = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".yaml", ".yml"):
        import yaml
        data = yaml.safe_load(raw) or {}
    else:
        data = json.loads(raw)
    cfg = ScoringConfig()
    if "weights" in data:
        cfg.weights.update(data["weights"])
    if "behavioral_weights" in data:
        cfg.behavioral_weights.update(data["behavioral_weights"])
    for k in ("related_skill_credit", "nice_to_have_bonus", "overqualified_penalty",
              "gem_semantic_min", "gem_behavioral_min", "gem_skill_min", "gem_skill_max"):
        if k in data:
            setattr(cfg, k, float(data[k]))
    return cfg


def write_json(result: dict[str, Any], path: str | Path) -> None:
    out = {k: v for k, v in result.items() if not k.startswith("_")}
    Path(path).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(result: dict[str, Any], path: str | Path) -> None:
    rows = result["shortlist"]
    cols = ["rank", "id", "name", "title", "final_score", "years_experience",
            "seniority", "flags", "matched_must_have", "missing_must_have", "explanation"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([
                r["rank"], r["id"], r["name"], r["title"], r["final_score"],
                r["years_experience"], r["seniority"],
                "|".join(r["flags"]),
                "|".join(r["matched_must_have"]),
                "|".join(r["missing_must_have"]),
                r["explanation"],
            ])
