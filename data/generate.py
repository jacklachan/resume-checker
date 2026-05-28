#!/usr/bin/env python
"""Generate a deterministic synthetic candidate pool for demos.

Produces a varied pool plus planted archetypes so ranking behavior is
observable: a near-perfect match, a 'hidden gem' (strong semantic+activity
but light on exact keywords), a keyword-stuffer with no activity, and an
overqualified principal. Run:  python data/generate.py
"""
from __future__ import annotations

import json
import random
from pathlib import Path

random.seed(42)

FIRST = ["Aarav", "Diya", "Vivaan", "Ananya", "Ishaan", "Saanvi", "Reyansh", "Aadhya",
         "Kabir", "Myra", "Arjun", "Anika", "Vihaan", "Navya", "Krishna", "Kiara",
         "Rohan", "Riya", "Dev", "Sara", "Aditya", "Tara", "Nikhil", "Meera",
         "Karthik", "Pooja", "Sameer", "Neha", "Yash", "Ira", "Aryan", "Zoya",
         "Manish", "Priya", "Rahul", "Sneha", "Varun", "Divya", "Akash", "Nisha"]
LAST = ["Sharma", "Patel", "Reddy", "Nair", "Iyer", "Gupta", "Singh", "Mehta",
        "Rao", "Bose", "Khan", "Das", "Joshi", "Menon", "Kulkarni", "Verma"]

ML_CORE = ["python", "machine learning", "deep learning", "pytorch", "tensorflow",
           "nlp", "llm", "scikit-learn", "pandas", "numpy"]
DATA = ["sql", "spark", "airflow", "data engineering", "snowflake", "dbt", "kafka"]
BACKEND = ["java", "go", "rest api", "microservices", "postgresql", "docker", "kubernetes"]
FRONTEND = ["javascript", "typescript", "react", "node.js", "graphql"]
CLOUD = ["aws", "gcp", "azure", "terraform", "ci/cd"]

TITLES = {
    "ml": ["Machine Learning Engineer", "ML Engineer", "Applied Scientist", "AI Engineer"],
    "ds": ["Data Scientist", "Senior Data Scientist", "Research Scientist"],
    "de": ["Data Engineer", "Analytics Engineer"],
    "be": ["Backend Engineer", "Software Engineer", "Platform Engineer"],
    "fe": ["Frontend Engineer", "Full-Stack Engineer"],
}
SENIORITY = ["junior", "mid", "senior", "lead", "principal"]


def pick(pool, k):
    k = min(k, len(pool))
    return random.sample(pool, k)


def activity(level: str) -> dict:
    if level == "high":
        return dict(last_active_days_ago=random.randint(1, 20),
                    contributions_last_year=random.randint(120, 400),
                    projects_shipped=random.randint(4, 12), open_source=True,
                    certifications_last_2y=random.randint(1, 4),
                    avg_tenure_months=random.randint(20, 42),
                    job_switches=random.randint(1, 3),
                    endorsements=random.randint(20, 80),
                    response_rate=round(random.uniform(0.6, 0.95), 2))
    if level == "low":
        return dict(last_active_days_ago=random.randint(200, 720),
                    contributions_last_year=random.randint(0, 15),
                    projects_shipped=random.randint(0, 2), open_source=False,
                    certifications_last_2y=0,
                    avg_tenure_months=random.randint(4, 10),
                    job_switches=random.randint(4, 8),
                    endorsements=random.randint(0, 8),
                    response_rate=round(random.uniform(0.0, 0.3), 2))
    return dict(last_active_days_ago=random.randint(20, 150),
                contributions_last_year=random.randint(20, 120),
                projects_shipped=random.randint(2, 6), open_source=random.random() < 0.4,
                certifications_last_2y=random.randint(0, 2),
                avg_tenure_months=random.randint(14, 36),
                job_switches=random.randint(2, 4),
                endorsements=random.randint(8, 30),
                response_rate=round(random.uniform(0.3, 0.7), 2))


def make(idx: int, archetype: str) -> dict:
    name = f"{random.choice(FIRST)} {random.choice(LAST)}"
    if archetype == "ml":
        skills = pick(ML_CORE, 6) + pick(CLOUD, 1)
        title = random.choice(TITLES["ml"]); yrs = random.randint(2, 9)
        act = activity(random.choice(["high", "mid", "mid"]))
    elif archetype == "ds":
        skills = pick(ML_CORE, 4) + pick(DATA, 2)
        title = random.choice(TITLES["ds"]); yrs = random.randint(2, 8)
        act = activity(random.choice(["mid", "high"]))
    elif archetype == "de":
        skills = pick(DATA, 4) + pick(["python", "sql"], 2) + pick(CLOUD, 1)
        title = random.choice(TITLES["de"]); yrs = random.randint(2, 7)
        act = activity("mid")
    elif archetype == "be":
        skills = pick(BACKEND, 4) + pick(CLOUD, 2)
        title = random.choice(TITLES["be"]); yrs = random.randint(1, 8)
        act = activity(random.choice(["mid", "low"]))
    else:  # fe
        skills = pick(FRONTEND, 4) + pick(["python", "rest api"], 1)
        title = random.choice(TITLES["fe"]); yrs = random.randint(1, 6)
        act = activity(random.choice(["mid", "low"]))

    sen = SENIORITY[min(len(SENIORITY) - 1, max(0, yrs // 2))]
    return {
        "id": f"C{idx:03d}", "name": name, "title": title,
        "summary": f"{title} with {yrs} years building {', '.join(skills[:3])} systems.",
        "skills": skills, "years_experience": yrs, "seniority": sen,
        "location": random.choice(["Bengaluru", "Hyderabad", "Pune", "Remote", "Delhi NCR"]),
        "remote_ok": random.random() < 0.7,
        "education": random.choice(["B.Tech CS", "M.Tech AI", "B.E.", "MSc Data Science", "self-taught"]),
        "past_roles": pick([t for ts in TITLES.values() for t in ts], 2),
        "industries": pick(["fintech", "healthtech", "e-commerce", "saas", "edtech"], 2),
        "activity": act,
    }


def planted() -> list[dict]:
    return [
        {  # near-perfect match
            "id": "C900", "name": "Aisha Khan", "title": "Senior Machine Learning Engineer",
            "summary": "Senior MLE shipping LLM and NLP products end to end; strong PyTorch.",
            "skills": ["python", "machine learning", "deep learning", "pytorch", "nlp", "llm", "aws"],
            "years_experience": 6, "seniority": "senior", "location": "Bengaluru", "remote_ok": True,
            "education": "M.Tech AI", "past_roles": ["ML Engineer", "Applied Scientist"],
            "industries": ["fintech", "saas"], "activity": activity("high"),
        },
        {  # HIDDEN GEM: light on exact keywords, heavy on adjacent + activity
            "id": "C901", "name": "Tenzin Dorjee", "title": "Independent AI Developer",
            "summary": "Self-taught builder. Shipped 9 open-source GPT/transformer apps this year; "
                       "deep PyTorch and Hugging Face work, fine-tuning LLMs on a budget.",
            "skills": ["python", "pytorch", "huggingface", "langchain"],  # no explicit 'machine learning'/'nlp'
            "years_experience": 3, "seniority": "mid", "location": "Remote", "remote_ok": True,
            "education": "self-taught", "past_roles": ["Indie Developer"],
            "industries": ["saas"],
            "activity": dict(last_active_days_ago=2, contributions_last_year=380, projects_shipped=11,
                             open_source=True, certifications_last_2y=3, avg_tenure_months=28,
                             job_switches=1, endorsements=64, response_rate=0.9),
        },
        {  # keyword stuffer: lists everything, no activity, churny
            "id": "C902", "name": "Rajat Malhotra", "title": "ML Engineer",
            "summary": "Machine learning, deep learning, NLP, LLM, PyTorch, TensorFlow expert.",
            "skills": ML_CORE + ["aws", "gcp"],
            "years_experience": 4, "seniority": "mid", "location": "Delhi NCR", "remote_ok": False,
            "education": "B.Tech CS", "past_roles": ["ML Engineer"], "industries": ["edtech"],
            "activity": activity("low"),
        },
        {  # overqualified principal
            "id": "C903", "name": "Sunita Iyer", "title": "Principal Applied Scientist",
            "summary": "15 years leading ML org; research to production at scale.",
            "skills": ["python", "machine learning", "deep learning", "pytorch", "nlp", "llm", "aws", "kubernetes"],
            "years_experience": 15, "seniority": "principal", "location": "Bengaluru", "remote_ok": True,
            "education": "PhD ML", "past_roles": ["Principal Scientist", "ML Lead"],
            "industries": ["fintech", "healthtech"], "activity": activity("mid"),
        },
    ]


def main() -> None:
    archetypes = (["ml"] * 12 + ["ds"] * 10 + ["de"] * 8 + ["be"] * 10 + ["fe"] * 6)
    random.shuffle(archetypes)
    pool = [make(i + 1, a) for i, a in enumerate(archetypes)]
    pool += planted()
    out = Path(__file__).with_name("candidates.json")
    out.write_text(json.dumps(pool, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(pool)} candidates -> {out}")


if __name__ == "__main__":
    main()
