#!/usr/bin/env python
"""India Runs — Intelligent Candidate Discovery CLI.

Examples
--------
  python run.py --jd data/sample_jd.txt --candidates data/candidates.json --top 10
  python run.py --jd data/sample_jd.json --candidates data/candidates.json \
                --config config.yaml --out out/ranked --backend hashing
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src import io_utils
from src.ranker import Ranker

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # render em-dashes etc. on Windows consoles


def _print_table(result: dict) -> None:
    job = result["job"]
    st = result["stats"]
    print(f"\nJD: {job['title'] or '(untitled)'}")
    print(f"  must-have : {', '.join(job['must_have_skills']) or '-'}")
    print(f"  nice      : {', '.join(job['nice_to_have_skills']) or '-'}")
    yrs = f"{job['min_years']:g}+" + (f"–{job['max_years']:g}" if job['max_years'] else "")
    print(f"  experience: {yrs}   seniority: {job['seniority'] or '-'}")
    print(f"  scored {st['candidates_scored']} candidates in {st['elapsed_ms']} ms "
          f"via {st['embedder']}\n")

    print(f"{'#':>2}  {'score':>5}  {'sem':>4} {'skl':>4} {'exp':>4} {'beh':>4}  "
          f"{'name':<22} flags")
    print("-" * 92)
    for r in result["shortlist"]:
        b = r["breakdown"]
        flags = ",".join(r["flags"])
        print(f"{r['rank']:>2}  {r['final_score']:.3f}  "
              f"{b['semantic']:.2f} {b['skill']:.2f} {b['experience']:.2f} {b['behavioral']:.2f}  "
              f"{r['name'][:22]:<22} {flags}")
    print()
    for r in result["shortlist"]:
        print(f"  #{r['rank']} {r['name']}: {r['explanation']}")
    print()

    gems = result.get("hidden_gems", [])
    if gems:
        print("Hidden gems (flagged below the cutoff — worth a recruiter look):")
        for r in gems:
            print(f"  #{r['rank']} {r['name']} ({r['final_score']:.3f}): {r['explanation']}")
        print()


def main() -> None:
    ap = argparse.ArgumentParser(description="Intelligent candidate ranking engine")
    ap.add_argument("--jd", required=True, help="JD file (.txt or .json)")
    ap.add_argument("--candidates", required=True, help="candidates .json")
    ap.add_argument("--config", default="config.yaml", help="scoring config (.yaml/.json)")
    ap.add_argument("--top", type=int, default=10, help="shortlist size")
    ap.add_argument("--backend", default="hashing",
                    choices=["hashing", "st"], help="embedding backend")
    ap.add_argument("--out", default="", help="output path prefix (writes .json and .csv)")
    args = ap.parse_args()

    candidates = io_utils.load_candidates(args.candidates)
    jd = io_utils.load_jd(args.jd)
    cfg = io_utils.load_config(args.config)

    ranker = Ranker(cfg=cfg, backend=args.backend).build_index(candidates)
    result = ranker.rank(jd, top_k=args.top)

    _print_table(result)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        io_utils.write_json(result, str(out) + ".json")
        io_utils.write_csv(result, str(out) + ".csv")
        print(f"wrote {out}.json and {out}.csv")


if __name__ == "__main__":
    main()
