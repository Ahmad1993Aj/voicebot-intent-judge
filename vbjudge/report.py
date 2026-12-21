"""Mismatch report: compares the bot's decision with the judge's decision."""

from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .intents import label_of
from .judge import JUDGE_ERROR


def build_rows(calls: list[dict], judgments: dict[str, dict], truth: dict[str, str] | None = None) -> list[dict]:
    """One flat row per call with bot decision, judge decision and mismatch flag."""
    truth = truth or {}
    rows = []
    for call in calls:
        j = judgments[call["session_id"]]
        expected = truth.get(call["session_id"])
        judge_ok = j["intent"] != JUDGE_ERROR
        rows.append(
            {
                "session_id": call["session_id"],
                "timestamp": call["timestamp"],
                "turns_raw": [t["text"] for t in call["turns"]],
                "turns_clean": call["clean_turns"],
                "clean_text": call["clean_text"],
                "pii_masked": call["pii_masked"],
                "bot_intent": call["bot_intent"],
                "bot_score": call["bot_score"],
                "judge_intent": j["intent"],
                "judge_confidence": j["confidence"],
                "judge_reasoning": j["reasoning"],
                "expected_intent": expected,
                "is_mismatch": judge_ok and call["bot_intent"] != j["intent"],
                "bot_correct": None if expected is None else call["bot_intent"] == expected,
                "judge_correct": None if expected is None or not judge_ok else j["intent"] == expected,
            }
        )
    return rows


def summarize(rows: list[dict], judge_name: str) -> dict:
    total = len(rows)
    errors = sum(r["judge_intent"] == JUDGE_ERROR for r in rows)
    mismatches = [r for r in rows if r["is_mismatch"]]
    labelled = [r for r in rows if r["expected_intent"] is not None]
    judged_labelled = [r for r in labelled if r["judge_intent"] != JUDGE_ERROR]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "judge": judge_name,
        "is_mock": judge_name.startswith("mock"),
        "total_calls": total,
        "judge_errors": errors,
        "mismatches": len(mismatches),
        "mismatch_rate": round(len(mismatches) / total, 4) if total else 0.0,
        "labelled_calls": len(labelled),
        "bot_accuracy": round(sum(r["bot_correct"] for r in labelled) / len(labelled), 4) if labelled else None,
        "judge_accuracy": (
            round(sum(r["judge_correct"] for r in judged_labelled) / len(judged_labelled), 4) if judged_labelled else None
        ),
        "pii_masked_calls": sum(bool(r["pii_masked"]) for r in rows),
        "mismatches_by_bot_intent": dict(Counter(r["bot_intent"] for r in mismatches).most_common()),
        "top_confusions": [
            {"bot": b, "judge": j, "count": n}
            for (b, j), n in Counter((r["bot_intent"], r["judge_intent"]) for r in mismatches).most_common(10)
        ],
    }


def write_outputs(rows: list[dict], summary: dict, out_dir: str | Path, suffix: str = "") -> dict[str, Path]:
    """Write results JSON (for the app), a CSV and a Markdown mismatch report."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": out / f"results{suffix}.json",
        "csv": out / f"mismatch_report{suffix}.csv",
        "md": out / f"mismatch_report{suffix}.md",
    }
    paths["json"].write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")

    mism = [r for r in rows if r["is_mismatch"]]
    with paths["csv"].open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["session_id", "timestamp", "transcript", "bot_intent", "bot_score", "judge_intent", "judge_confidence", "judge_reasoning", "expected_intent"])
        for r in mism:
            w.writerow([r["session_id"], r["timestamp"], r["clean_text"], r["bot_intent"], r["bot_score"],
                        r["judge_intent"], r["judge_confidence"], r["judge_reasoning"], r["expected_intent"] or ""])

    lines = [
        "# Mismatch report",
        "",
        f"Judge: `{summary['judge']}` · generated {summary['generated_at']}",
        "",
        "| Calls | Mismatches | Rate | Bot accuracy* | Judge accuracy* |",
        "|---|---|---|---|---|",
        f"| {summary['total_calls']} | {summary['mismatches']} | {summary['mismatch_rate']:.1%} | "
        f"{_pct(summary['bot_accuracy'])} | {_pct(summary['judge_accuracy'])} |",
        "",
        "\\* against the hand-written labels of the synthetic data set.",
        "",
        "## Mismatches (bot vs. judge)",
        "",
    ]
    for r in sorted(mism, key=lambda r: -(r["judge_confidence"] or 0)):
        lines += [
            f"### {r['session_id'][-8:]} · {label_of(r['bot_intent'])} → {label_of(r['judge_intent'])}",
            f"> {r['clean_text']}",
            "",
            f"- Bot: `{r['bot_intent']}` (score {r['bot_score']})",
            f"- Judge: `{r['judge_intent']}` (confidence {r['judge_confidence']})",
            f"- Reasoning: {r['judge_reasoning']}",
            "",
        ]
    paths["md"].write_text("\n".join(lines), encoding="utf-8")
    return paths


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1%}"