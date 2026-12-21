"""Command line entry point: extract -> preprocess -> judge -> report.

Examples
  uv run python -m vbjudge.run --judge mock             # no API key, dev only -> results.mock.json
  uv run python -m vbjudge.run --judge llm              # real LLM judge        -> results.json
  uv run python -m vbjudge.run --judge llm --limit 5    # smoke test with 5 calls
  uv run python -m vbjudge.run --source odata ...       # live Cognigy OData endpoint
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .config import llm_settings, load_dotenv
from .extract import extract_from_files, extract_from_odata
from .judge import JudgeError, LLMJudge, OracleMockJudge
from .preprocess import preprocess_calls
from .report import build_rows, summarize, write_outputs


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judge", choices=["llm", "mock"], default="llm")
    ap.add_argument("--source", choices=["files", "odata"], default="files")
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--out-dir", default="data/results")
    ap.add_argument("--cache", default="data/cache/judge_cache.json", help="LLM answer cache (re-runs cost no quota)")
    ap.add_argument("--rpm", type=float, default=8, help="max LLM requests per minute (Groq free tier: 10)")
    ap.add_argument("--limit", type=int, help="only judge the first N calls")
    ap.add_argument("--since", help="odata: only records after this ISO timestamp")
    args = ap.parse_args(argv)

    # 1) extract
    if args.source == "odata":
        base, key = os.environ.get("COGNIGY_ODATA_BASE"), os.environ.get("COGNIGY_API_KEY")
        if not (base and key):
            print("Set COGNIGY_ODATA_BASE (e.g. https://odata-trial.cognigy.ai) and COGNIGY_API_KEY.", file=sys.stderr)
            return 2
        calls = extract_from_odata(base, key, since=args.since)
    else:
        calls = extract_from_files(args.raw_dir)
    if args.limit:
        calls = calls[: args.limit]
    print(f"[1/4] extracted {len(calls)} calls")

    # 2) preprocess
    calls = preprocess_calls(calls)
    print(f"[2/4] preprocessed, personal data masked in {sum(bool(c['pii_masked']) for c in calls)} calls")

    truth_path = Path(args.raw_dir) / "ground_truth.json"
    truth = json.loads(truth_path.read_text(encoding="utf-8")) if truth_path.exists() else {}

    # 3) judge
    if args.judge == "mock":
        oracle = {c["clean_text"]: truth[c["session_id"]] for c in calls if c["session_id"] in truth}
        judge, suffix = OracleMockJudge(oracle), ".mock"
        print("[3/4] judging with the MOCK oracle (development only, no LLM)")
    else:
        cfg = llm_settings()
        try:
            judge = LLMJudge(
                cfg["api_key"], cfg["base_url"], cfg["model"], rpm=args.rpm,
                cache_path=args.cache, reasoning_effort=cfg["reasoning_effort"],
            )
        except JudgeError as exc:
            print(f"error: {exc}\nCreate a free key (e.g. https://console.groq.com) and put it into .env", file=sys.stderr)
            return 2
        suffix = ""
        print(f"[3/4] judging with {judge.name} at {cfg['base_url']} ({args.rpm:g} req/min)")

    judgments: dict[str, dict] = {}
    for n, call in enumerate(calls, 1):
        try:
            judgments[call["session_id"]] = judge.judge(call["clean_turns"])
        except JudgeError as exc:
            print(f"      stopped at call {n}: {exc}", file=sys.stderr)
            return 1
        j = judgments[call["session_id"]]
        flag = "MISMATCH" if j["intent"] != call["bot_intent"] else "ok"
        print(f"      {n:>3}/{len(calls)} {call['bot_intent']:<22} -> {j['intent']:<22} {flag}{'  (cached)' if j.get('cached') else ''}")

    # 4) report
    rows = build_rows(calls, judgments, truth)
    summary = summarize(rows, judge.name)
    paths = write_outputs(rows, summary, args.out_dir, suffix)
    print(f"[4/4] {summary['mismatches']} mismatches / {summary['total_calls']} calls ({summary['mismatch_rate']:.1%})")
    print("      wrote " + ", ".join(str(p) for p in paths.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())