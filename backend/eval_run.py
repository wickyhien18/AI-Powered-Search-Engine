"""
eval_run.py - Run the evaluation question set once and save everything to JSON.

Per case it does:
  1. (follow-ups only) rewrite the question with the history, exactly like /ask.
  2. Call Tavily ONCE and store the raw results with their scores.
  3. Re-apply the production source filter offline at MIN_SCORE 0.00 and 0.20.
     No second Tavily call, so both settings see the SAME search results.
  4. Generate an answer for each setting. If both settings keep the same
     sources, the LLM runs once and the answer is shared (no sampling noise).

Cost: one Tavily credit per case (20 with the default set) plus Groq calls.
Rate limiting is bypassed on purpose: functions are called directly, not over HTTP.

Run from backend/:
    python eval_run.py --only n01,f01                      # smoke test: 2 credits
    python eval_run.py                                     # full run
    python eval_run.py --resume eval_runs/run-XXXX.json    # continue after a crash

Freeze CASES before the first full run and do not edit them after seeing results,
otherwise the set gets tuned to the answers it is supposed to measure.
"""

import argparse
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

# Rate limiting stays off and the real chat database is never touched.
os.environ["REDIS_URL"] = ""
import db

db.DB_PATH = os.path.join(tempfile.gettempdir(), "eval_unused_chat_history.db")

import main  # noqa: E402  (reuses the production prompts and LLM client)
import search  # noqa: E402  (reuses the production source filter)
from config import LLM_MODEL  # noqa: E402

MAX_RESULTS = 5  # same default as /ask
ARM_KEYS = ["0.00", "0.20"]  # MIN_SCORE settings compared in this run
PRODUCTION_ARM = "0.20"
# Same text as main.ask returns when no source survives the filter.
NO_SOURCES_ANSWER = "I could not find any relevant web sources for this question."

# group: normal | ambiguous | follow_up. A follow-up is asked after the PRODUCTION
# answer of the case named in "after", which becomes its conversation history.
CASES = [
    {"id": "n01", "group": "normal", "query": "why are musicians protesting"},
    {"id": "n02", "group": "normal", "query": "when was the song Hind's Hall by Macklemore released"},
    {"id": "n03", "group": "normal", "query": "why did Daniel Ek step down as Spotify CEO"},
    {"id": "n04", "group": "normal", "query": "how does retrieval augmented generation reduce hallucinations"},
    {"id": "n05", "group": "normal", "query": "what is the difference between TCP and UDP"},
    {"id": "n06", "group": "normal", "query": "who won the 2025 Nobel Prize in Physics"},
    {"id": "n07", "group": "normal", "query": "what were the main causes of the 2008 financial crisis"},
    {"id": "n08", "group": "normal", "query": "how do mRNA vaccines work"},
    {"id": "n09", "group": "normal", "query": "minimum wage in Vietnam by region 2026"},
    {"id": "n10", "group": "normal", "query": "why is Canberra the capital of Australia"},
    {"id": "a01", "group": "ambiguous", "query": "first"},
    {"id": "a02", "group": "ambiguous", "query": "apple"},
    {"id": "a03", "group": "ambiguous", "query": "mercury"},
    {"id": "a04", "group": "ambiguous", "query": "java"},
    {"id": "a05", "group": "ambiguous", "query": "tell me more about it"},
    {"id": "f01", "group": "follow_up", "after": "n01", "query": "tell me more about the Spotify protest"},
    {"id": "f02", "group": "follow_up", "after": "n02", "query": "what was the reaction to it"},
    {"id": "f03", "group": "follow_up", "after": "n03", "query": "who replaced him"},
    {"id": "f04", "group": "follow_up", "after": "n05", "query": "which one is better for video streaming"},
    {"id": "f05", "group": "follow_up", "after": "n08", "query": "what are the side effects"},
]


class ReplayClient:
    """Stands in for TavilyClient and returns a stored response, so the real
    search.web_search() filter can be re-run offline at any threshold."""

    def __init__(self, response):
        self._response = response

    def search(self, **kwargs):
        return self._response


def timed(fn, *args):
    start = time.perf_counter()
    result = fn(*args)
    return result, time.perf_counter() - start


def with_retry(fn, *args, attempts=3, delay=10):
    """Retry on any error (rate limits, timeouts). Only the successful attempt
    is timed, so retries do not distort the latency numbers."""
    for i in range(attempts):
        try:
            return fn(*args)
        except Exception as e:  # noqa: BLE001
            if i == attempts - 1:
                raise
            print(f"   retry {i + 1}/{attempts - 1} after {type(e).__name__}: {e}")
            time.sleep(delay * (i + 1))


def fetch_raw(query):
    if search._client is None:
        raise RuntimeError("TAVILY_API_KEY is not set")
    return search._client.search(query=query, search_depth="basic", max_results=MAX_RESULTS)


def sources_for(raw_response, query, min_score):
    """Run the production filter (search.web_search) on stored results."""
    saved_client, saved_min = search._client, search.MIN_SCORE
    search._client = ReplayClient(raw_response)
    search.MIN_SCORE = min_score
    try:
        return search.web_search(query, max_results=MAX_RESULTS)
    finally:
        search._client, search.MIN_SCORE = saved_client, saved_min


def answer_for(query, history, sources):
    if not sources:
        return {"answer": NO_SOURCES_ANSWER, "llm_called": False, "answer_seconds": 0.0, "error": None}
    answer, seconds = with_retry(timed, main.generate_answer, query, history, sources)
    error = None if answer.strip() else "empty answer"
    return {"answer": answer, "llm_called": True, "answer_seconds": seconds, "error": error}


def run_case(case, done):
    history = []
    if case.get("after"):
        base = done.get(case["after"])
        base_answer = base["arms"][PRODUCTION_ARM]["answer"] if base else ""
        if not base_answer:
            raise RuntimeError(f"base case {case['after']} has no answer to use as history")
        history = [
            {"role": "user", "content": base["query"]},
            {"role": "assistant", "content": base_answer},
        ]
    chat_history = [main.ChatTurn(**turn) for turn in history]

    if chat_history:
        search_query, rewrite_seconds = with_retry(
            timed, main.rewrite_query_with_history, case["query"], chat_history
        )
    else:
        search_query, rewrite_seconds = case["query"], 0.0

    raw, tavily_seconds = with_retry(timed, fetch_raw, search_query)
    results = [
        {
            "title": r.get("title"),
            "url": r.get("url"),
            "score": r.get("score"),
            # What the LLM would actually see for this result (footnotes removed).
            "snippet_seen": search.strip_reference_lines(r.get("content") or ""),
            "content": r.get("content"),
        }
        for r in raw.get("results", [])
    ]

    sources_by_arm = {
        key: sources_for(raw, search_query, float(key)) for key in ARM_KEYS
    }
    arms = {}
    production = answer_for(case["query"], chat_history, sources_by_arm[PRODUCTION_ARM])
    arms[PRODUCTION_ARM] = {**production, "sources": sources_by_arm[PRODUCTION_ARM], "reused_from": None}
    for key in ARM_KEYS:
        if key == PRODUCTION_ARM:
            continue
        if sources_by_arm[key] == sources_by_arm[PRODUCTION_ARM]:
            # Identical input: reuse the answer instead of paying sampling noise.
            arms[key] = {**production, "sources": sources_by_arm[key], "reused_from": PRODUCTION_ARM}
        else:
            arms[key] = {
                **answer_for(case["query"], chat_history, sources_by_arm[key]),
                "sources": sources_by_arm[key],
                "reused_from": None,
            }

    return {
        "id": case["id"],
        "group": case["group"],
        "query": case["query"],
        "after": case.get("after"),
        "history": history,
        "search_query": search_query,
        "rewrite_seconds": rewrite_seconds,
        "tavily": {
            "seconds": tavily_seconds,
            "reported_seconds": raw.get("response_time"),
            "results": results,
        },
        "arms": arms,
        "error": None,
    }


def save(path, run):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")


def run(cases, out_dir="eval_runs", delay=3.0, resume_path=None, only=None):
    if search.MIN_SCORE != 0.20:
        print(f"WARNING: production MIN_SCORE is {search.MIN_SCORE}, the 0.20 arm is not the production setting.")

    if resume_path:
        path = Path(resume_path)
        run_data = json.loads(path.read_text(encoding="utf-8"))
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        path = Path(out_dir) / f"run-{stamp}.json"
        run_data = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "llm_model": LLM_MODEL,
            "max_results": MAX_RESULTS,
            "arms": ARM_KEYS,
            "production_arm": PRODUCTION_ARM,
            "cases": [],
        }

    selected = [c for c in cases if only is None or c["id"] in only]
    done = {c["id"]: c for c in run_data["cases"] if not c.get("error")}
    run_data["cases"] = list(done.values())

    for case in selected:
        if case["id"] in done:
            print(f"{case['id']}: already done, skipping")
            continue
        print(f"{case['id']} [{case['group']}] {case['query']!r}")
        try:
            record = run_case(case, done)
        except Exception as e:  # noqa: BLE001
            print(f"   FAILED: {type(e).__name__}: {e}")
            record = {"id": case["id"], "group": case["group"], "query": case["query"], "error": f"{type(e).__name__}: {e}"}
        else:
            done[case["id"]] = record
            kept = len(record["arms"][PRODUCTION_ARM]["sources"])
            print(
                f"   search_query={record['search_query']!r} results={len(record['tavily']['results'])} "
                f"kept@0.20={kept} tavily={record['tavily']['seconds']:.1f}s"
            )
        run_data["cases"] = [c for c in run_data["cases"] if c["id"] != case["id"]] + [record]
        save(path, run_data)  # after every case, so a crash never loses paid searches
        time.sleep(delay)

    print(f"\nSaved: {path}")
    print(f"Next:  python eval_sheets.py {path}")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", help="comma-separated case ids, e.g. n01,f01")
    parser.add_argument("--resume", help="path of an earlier run JSON to continue")
    parser.add_argument("--delay", type=float, default=3.0, help="seconds to wait between cases")
    parser.add_argument("--out", default="eval_runs", help="output folder")
    args = parser.parse_args()
    only_ids = set(args.only.split(",")) if args.only else None
    run(CASES, out_dir=args.out, delay=args.delay, resume_path=args.resume, only=only_ids)
    sys.exit(0)
