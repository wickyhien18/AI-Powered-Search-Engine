"""
eval_sheets.py - Turn an eval_run JSON file into labeling sheets and a summary.
No network calls and no credits: run it as often as you like.

Usage (from backend/):
    python eval_sheets.py                                # newest run in eval_runs/
    python eval_sheets.py eval_runs/run-XXXX.json

Writes next to the JSON file:
    <run>_claims.csv    one row per sentence of each answer  -> fill the "label" column
    <run>_sources.csv   one row per Tavily result            -> fill the "label" column
    labeling_guide.txt  what each label means
"""

import csv
import json
import math
import re
import sys
from pathlib import Path

CITATION = re.compile(r"\[(\d{1,2})\]")
ONLY_CITATIONS = re.compile(r"^(?:\[\d{1,2}\]\s*)+[.!?]?$")

GUIDE = """\
CLAIMS SHEET - one label per row (leave "skip" rows out of every percentage)
  ok            the cited source's snippet states this claim
  wrong_source  another source in the list states it, but not the one cited
  unsupported   no source in the list states it (made up, or from model memory)
  misread       a snippet contains the words or numbers but means something else
                (example: a footnote date read as the event date)
  no_citation   a factual claim with no [n] at all
  skip          not a factual claim (example: "The sources do not say ...")
  Citation accuracy = ok / (all labeled rows except skip).
  Column invalid_cite = TRUE means the answer cites a number with no matching source.

SOURCES SHEET - one label per Tavily result
  relevant      the snippet contains information that answers the question
  partial       on topic, but does not answer the question
  irrelevant    off topic, page boilerplate, or empty snippet
  Precision@k = relevant / k. Use kept_0.00 / kept_0.20 to see what each
  MIN_SCORE setting would have let through.
"""


def percentile(values, p):
    """Nearest-rank percentile. With few samples p95 is simply the slowest one."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(p / 100 * len(ordered)))
    return ordered[rank - 1]


def split_claims(answer):
    claims = []
    for line in answer.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        line = re.sub(r"^(?:[-*\u2022]|\d+[.)])\s+", "", line).replace("**", "")
        for piece in re.split(r"(?<=[.!?])\s+", line):
            piece = piece.strip()
            if not piece:
                continue
            if claims and ONLY_CITATIONS.match(piece):
                claims[-1] += " " + piece  # a citation that drifted onto its own piece
            else:
                claims.append(piece)
    return claims


def claim_rows(case):
    rows = []
    for arm_key, arm in case["arms"].items():
        if arm.get("reused_from") or not arm.get("answer"):
            continue  # identical to another arm, or failed: nothing new to label
        sources = arm["sources"]
        for number, claim in enumerate(split_claims(arm["answer"]), start=1):
            cited = [int(n) for n in CITATION.findall(claim)]
            valid = [n for n in cited if 1 <= n <= len(sources)]
            cited_text = "\n\n".join(
                f"[{n}] {sources[n - 1]['title']} ({sources[n - 1]['url']})\n{sources[n - 1]['snippet']}"
                for n in dict.fromkeys(valid)
            )
            rows.append(
                {
                    "case_id": case["id"],
                    "group": case["group"],
                    "arm_min_score": arm_key,
                    "claim_no": number,
                    "claim": claim,
                    "cited": " ".join(f"[{n}]" for n in cited),
                    "invalid_cite": any(n not in valid for n in cited),
                    "cited_sources": cited_text,
                    "label": "",
                    "note": "",
                }
            )
    return rows


def source_rows(case):
    kept = {key: {s["url"] for s in arm["sources"]} for key, arm in case["arms"].items()}
    rows = []
    for rank, result in enumerate(case["tavily"]["results"], start=1):
        rows.append(
            {
                "case_id": case["id"],
                "group": case["group"],
                "search_query": case["search_query"],
                "rank": rank,
                "score": result["score"],
                **{f"kept_{key}": result["url"] in kept[key] for key in case["arms"]},
                "title": result["title"],
                "url": result["url"],
                "snippet_seen": result["snippet_seen"],
                "label": "",
                "note": "",
            }
        )
    return rows


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as f:  # BOM: spreadsheets read UTF-8 correctly
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def fmt(value):
    return "n/a" if value is None else f"{value:.2f}s"


def print_summary(run):
    cases = [c for c in run["cases"] if not c.get("error")]
    failed = [c for c in run["cases"] if c.get("error")]
    prod = run["production_arm"]
    print(f"\nRun of {run['created_at']} | model={run['llm_model']} | ok={len(cases)} failed={len(failed)}")
    for c in failed:
        print(f"  FAILED {c['id']}: {c['error']}")

    empty = [c["id"] for c in cases if c["arms"][prod].get("error")]
    if empty:
        print(f"  empty LLM answers: {empty}")

    tavily = [c["tavily"]["seconds"] for c in cases]
    rewrite = [c["rewrite_seconds"] for c in cases if c["rewrite_seconds"] > 0]
    answer = [c["arms"][prod]["answer_seconds"] for c in cases if c["arms"][prod]["llm_called"]]
    total = [
        c["rewrite_seconds"] + c["tavily"]["seconds"] + c["arms"][prod]["answer_seconds"] for c in cases
    ]
    print("\nLatency from this machine (in-process, not the deployed site):")
    for name, values in [("tavily", tavily), ("rewrite (follow-ups)", rewrite), ("answer LLM", answer), ("total /ask-like", total)]:
        print(f"  {name:<22} n={len(values):<3} p50={fmt(percentile(values, 50))} p95={fmt(percentile(values, 95))}")

    dropped = [c["id"] for c in cases if len(c["arms"][prod]["sources"]) < len(c["arms"][run["arms"][0]]["sources"])]
    zero = [c["id"] for c in cases if not c["arms"][prod]["sources"]]
    print(f"\nMIN_SCORE effect: 0.20 dropped at least one source in {len(dropped)} cases {dropped}")
    print(f"  cases left with zero sources at 0.20: {zero}")

    for key in run["arms"]:
        invalid = sum(r["invalid_cite"] for c in cases for r in claim_rows(c) if r["arm_min_score"] == key)
        print(f"  claims citing a non-existent source number (arm {key}): {invalid}")


def main():
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
    else:
        runs = sorted(Path("eval_runs").glob("run-*.json"))
        if not runs:
            sys.exit("No run found in eval_runs/. Run eval_run.py first.")
        path = runs[-1]

    run = json.loads(path.read_text(encoding="utf-8"))
    cases = [c for c in run["cases"] if not c.get("error")]

    claims = [row for c in cases for row in claim_rows(c)]
    sources = [row for c in cases for row in source_rows(c)]
    stem = path.with_suffix("")
    write_csv(Path(f"{stem}_claims.csv"), claims)
    write_csv(Path(f"{stem}_sources.csv"), sources)
    (path.parent / "labeling_guide.txt").write_text(GUIDE, encoding="utf-8")

    print(f"Wrote {stem}_claims.csv ({len(claims)} rows to label)")
    print(f"Wrote {stem}_sources.csv ({len(sources)} rows to label)")
    print(f"Wrote {path.parent / 'labeling_guide.txt'}")
    print_summary(run)


if __name__ == "__main__":
    main()
