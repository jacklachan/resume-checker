# India Runs Hackathon — Project Log

Running record of decisions, status, and work. Update every session so context never lost.

---

## Project Summary

- **Event:** India Runs hackathon
- **Track:** 01 — The Data & AI Challenge: Intelligent Candidate Discovery
- **Goal:** AI engine ranks candidates for a job description like a great recruiter — semantic fit, not keyword matching. Judges emphasize "hidden gems", activity/behavioral signals, "beyond keywords", "lightning-fast" output.
- **Project dir:** `d:\projects\india run`

## Deliverables

1. Clean GitHub repo with working code
2. Deck/PPT as PDF explaining approach
3. Ranked output file in organizer's predefined format

## Agreed Architecture (hybrid-lean, speed-first)

- Precomputed vector retrieval — sentence-transformers, offline-capable, cosine/FAISS at query time
- Weighted feature reranker — skill match, experience fit, behavioral/activity signals
- LLM kept OFF the hot path — used only for JD parsing + top-K explanation text
- Behavioral signals = the differentiator vs keyword search
- Scoring must be explainable (show WHY each candidate ranked) for recruiter trust
- Build config-driven skeleton with mock data now; plug real data when it arrives

## Why these choices

- User prioritized speed ("lightning-fast") as key constraint
- User wanted recommendation-driven stack (didn't pick one themselves)

## Status

- **2026-05-28:** Dataset + real JD NOT yet provided by organizers — will arrive later.
- **2026-05-28:** Working PoC built end-to-end. Runs offline on numpy in ~7-9 ms for 50 candidates. All 5 smoke/behavioral tests pass. Demo narrative verified.
- Intro session: 29 May 2026, 4-5 PM IST (submission map + common mistakes). Watch via dashboard Interaction section.

## Build Notes

- Python 3.14.3 on this machine. torch/sentence-transformers NOT installed (likely no 3.14 wheels) → default embedder is pure-numpy hashing TF-IDF; ST is optional `--backend st` with auto-fallback.
- Pipeline: jd_parser -> embedder (precompute pool) -> cosine retrieve -> weighted rerank (semantic/skill/experience/behavioral) -> explain. All in `src/`.
- Skill ontology (`src/skills.py`) gives adjacent-skill credit + embedding expansion = "beyond keywords".
- Hidden-gem detection: high semantic + high behavioral + skill in band [0.40,0.70]. Surfaced in own output section even if below top-K.
- Demo verified: perfect match #1; keyword-stuffer (skill 1.00, activity 0.07) sinks to #16 below hidden gem; 15y principal flagged overqualified.
- Output: JSON + CSV via `--out`. Config-driven weights in `config.yaml`.
- Run: `python data/generate.py` then `python run.py --jd data/sample_jd.json --candidates data/candidates.json --top 10 --out out/ranked`

## Decision History

- 2026-05-28: Chose hybrid-lean architecture (see above).
- 2026-05-28: numpy hashing embedder as guaranteed offline backend (Python 3.14, no torch wheels); ST pluggable later.
- 2026-05-28: Built full working PoC with synthetic 50-candidate pool + planted archetypes.

## Open Questions / Blockers

- Waiting on organizer dataset + real JD format.
- Organizer's required output format unknown.

## Next Steps

- [ ] Build config-driven skeleton with mock data
- [ ] Confirm output format once organizers provide it
