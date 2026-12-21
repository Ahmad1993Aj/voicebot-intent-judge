import csv
import json
from pathlib import Path

import pytest

from vbjudge.extract import extract_from_files
from vbjudge.judge import JUDGE_ERROR, OracleMockJudge
from vbjudge.preprocess import preprocess_calls
from vbjudge.report import build_rows, summarize, write_outputs
from vbjudge.run import main

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


@pytest.fixture(scope="module")
def pipeline():
    calls = preprocess_calls(extract_from_files(RAW))
    truth = json.loads((RAW / "ground_truth.json").read_text(encoding="utf-8"))
    judge = OracleMockJudge({c["clean_text"]: truth[c["session_id"]] for c in calls})
    judgments = {c["session_id"]: judge.judge(c["clean_turns"]) for c in calls}
    rows = build_rows(calls, judgments, truth)
    return calls, judgments, rows, summarize(rows, judge.name)


def test_report_flags_the_five_designed_mismatches(pipeline):
    _, _, rows, summary = pipeline
    assert summary["mismatches"] == 5 and summary["total_calls"] == 60
    assert summary["is_mock"] is True
    assert summary["judge_accuracy"] == 1.0
    assert summary["bot_accuracy"] == pytest.approx(55 / 60, abs=1e-3)
    assert all(r["bot_correct"] is False for r in rows if r["is_mismatch"])


def test_judge_errors_are_not_counted_as_mismatches(pipeline):
    calls, judgments, _, _ = pipeline
    broken = {**judgments, calls[0]["session_id"]: {"intent": JUDGE_ERROR, "confidence": 0.0, "reasoning": "x"}}
    rows = build_rows(calls, broken)
    summary = summarize(rows, "m")
    assert summary["judge_errors"] == 1
    assert rows[0]["is_mismatch"] is False
    assert summary["bot_accuracy"] is None  # no labels passed


def test_write_outputs_creates_json_csv_and_markdown(pipeline, tmp_path):
    _, _, rows, summary = pipeline
    paths = write_outputs(rows, summary, tmp_path, suffix=".mock")
    data = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert len(data["rows"]) == 60 and data["summary"]["mismatches"] == 5
    with paths["csv"].open(encoding="utf-8") as fh:
        assert len(list(csv.DictReader(fh))) == 5
    assert paths["md"].read_text(encoding="utf-8").startswith("# Mismatch report")
    assert paths["json"].name == "results.mock.json"


def test_cli_mock_run_writes_mock_results(tmp_path, capsys):
    code = main(["--judge", "mock", "--raw-dir", str(RAW), "--out-dir", str(tmp_path)])
    assert code == 0
    assert (tmp_path / "results.mock.json").exists()
    assert not (tmp_path / "results.json").exists()  # a mock run never overwrites real results
    assert "5 mismatches / 60 calls" in capsys.readouterr().out


def test_cli_llm_run_without_key_fails_cleanly(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)  # no .env here
    code = main(["--judge", "llm", "--raw-dir", str(RAW), "--out-dir", str(tmp_path / "out")])
    assert code == 2
    assert "LLM_API_KEY" in capsys.readouterr().err