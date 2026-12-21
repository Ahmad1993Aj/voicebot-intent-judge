import json
from pathlib import Path

from vbjudge.extract import build_calls, extract_from_files, fetch_collection
from vbjudge.intents import INTENT_IDS

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def _conv(sid, iid, ts, text, kind="input", source="user"):
    return {"sessionId": sid, "inputId": iid, "timestamp": ts, "inputText": text, "type": kind,
            "source": source, "channel": "voice", "projectName": "P"}


def test_build_calls_joins_text_and_intent_and_ignores_bot_records():
    conv = [
        _conv("s1", "a", "2026-01-01T10:00:02.000Z", "second turn"),
        _conv("s1", "a0", "2026-01-01T10:00:00.000Z", "first turn"),
        _conv("s1", "b", "2026-01-01T10:00:03.000Z", None, kind="output", source="bot"),
    ]
    ana = [
        {"inputId": "a0", "intent": None, "intentScore": 0.3},
        {"inputId": "a", "intent": "claim_status", "intentScore": 0.8},
    ]
    (call,) = build_calls(conv, ana)
    assert [t["text"] for t in call["turns"]] == ["first turn", "second turn"]
    assert call["bot_intent"] == "claim_status" and call["bot_score"] == 0.8


def test_build_calls_without_any_intent():
    (call,) = build_calls([_conv("s", "x", "2026-01-01T10:00:00.000Z", "hello")], [])
    assert call["bot_intent"] == "none"


def test_keyset_pagination_follows_last_timestamp():
    pages = {
        None: [{"timestamp": "t1"}, {"timestamp": "t2"}],
        "t2": [{"timestamp": "t3"}],
    }
    seen_urls = []

    def fake_fetch(url):
        seen_urls.append(url)
        key = "t2" if "gt%20%27t2%27" in url else None
        return {"value": pages[key]}

    out = fetch_collection("https://odata.example/", "KEY", "Conversations", page_size=2, fetch_json=fake_fetch)
    assert [r["timestamp"] for r in out] == ["t1", "t2", "t3"]
    assert len(seen_urls) == 2 and "/v2.4/Conversations?" in seen_urls[0]


def test_dataset_extracts_60_calls_with_5_designed_errors():
    calls = extract_from_files(RAW)
    truth = json.loads((RAW / "ground_truth.json").read_text(encoding="utf-8"))
    assert len(calls) == 60
    assert sum(c["bot_intent"] != truth[c["session_id"]] for c in calls) == 5
    assert {truth[c["session_id"]] for c in calls} == set(INTENT_IDS)