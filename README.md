# Intelligent Candidate Discovery

India Runs — Track 01 (Data & AI Challenge). An AI recruiting engine that **ranks**
candidates against a job description the way a great recruiter would: semantic fit,
not keyword matching, fused with career and **activity/behavioral signals**.

It doesn't just filter — it explains *why* each candidate ranks where they do, and it
surfaces **hidden gems**: strong, active candidates who are under-keyworded and would
be missed by a naive keyword filter.

## Why this design

Speed-first, hybrid-lean, fully offline-capable:

1. **Deep job understanding** — `jd_parser` turns a complex free-text or structured
   JD into structured requirements (must/nice skills, years, seniority).
2. **Contextual relevance** — dense embeddings score JD↔profile semantic fit. The
   default backend is a pure-numpy hashing TF-IDF embedder enriched with a skill
   ontology (so *PyTorch* surfaces *machine learning*) — zero heavy deps, deterministic,
   millisecond-fast. Swap in `sentence-transformers` with `--backend st` for dense
   semantics when torch is available.
3. **Signal integration** — a transparent weighted reranker fuses four signals, each
   inspectable in `[0,1]`:
   - `semantic` — contextual fit (beyond keywords)
   - `skill` — must/nice coverage, with partial credit for *adjacent* skills
   - `experience` — years + seniority fit (penalizes under- and over-shoot)
   - `behavioral` — recency, contributions, shipped projects, tenure quality,
     endorsements, responsiveness — the differentiator vs keyword search
4. **The output** — a fast, ranked shortlist with a per-candidate score breakdown,
   matched/missing skills, flags (`hidden_gem`, `overqualified`, `high_activity`) and a
   one-line rationale. Written as JSON + CSV.

Embeddings over the candidate pool are precomputed once (offline). At query time only
the JD is embedded, then cosine retrieval + rerank — so it stays lightning-fast.

## Quick start

```bash
pip install -r requirements.txt
python data/generate.py          # build a 50-candidate demo pool (deterministic)
python run.py --jd data/sample_jd.json --candidates data/candidates.json --top 10 --out out/ranked
```

Raw-text JDs work too: `--jd data/sample_jd.txt`.
Tune weights/thresholds in `config.yaml` (no code changes).

## What the demo shows

- A near-perfect match ranks #1.
- A **keyword-stuffer** (lists every required skill, zero activity) is pushed *down* —
  it ranks *below* a hidden gem that's missing a keyword. That's the "beyond keywords" thesis.
- A 15-year principal is flagged `overqualified`.
- Hidden gems flagged below the cutoff are surfaced in a dedicated section.

## Layout

```
run.py              CLI entrypoint
config.yaml         scoring weights + thresholds
src/
  schema.py         Candidate / JobDescription / ScoredCandidate
  jd_parser.py      JD -> structured requirements
  skills.py         skill normalization + ontology (aliases, related skills)
  embedder.py       numpy hashing backend (+ optional sentence-transformers)
  scorer.py         component scores, weighted aggregate, hidden-gem detection
  ranker.py         pipeline: parse -> embed -> retrieve -> rerank
  explain.py        recruiter-readable rationale
  io_utils.py       load inputs, write JSON/CSV
data/               synthetic generator + sample JDs
tests/              smoke + behavioral tests
```

## Tests

```bash
python tests/test_smoke.py        # or: python -m pytest -q
```

## Plugging in real data

The organizer dataset is not yet released. When it arrives:
- Map their candidate schema to `Candidate` in `src/io_utils.py` (or pre-convert to the
  JSON shape in `data/candidates.json`).
- Adjust `config.yaml` weights to the role profile.
- Match the required output columns in `io_utils.write_csv` / `write_json`.
