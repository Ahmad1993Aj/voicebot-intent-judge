import json
from collections import Counter
from pathlib import Path

from dataset_cases import CASES

from vbjudge.intents import INTENT_IDS

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def test_60_cases_with_5_per_intent():
    counts = Counter(c["expected"] for c in CASES)
    assert len(CASES) == 60
    assert set(counts) == set(INTENT_IDS)
    assert set(counts.values()) == {5}


def test_case_keys_are_unique():
    assert len({c["key"] for c in CASES}) == 60


def test_bot_intents_exist_and_exactly_5_are_wrong():
    assert {c["bot"] for c in CASES} <= set(INTENT_IDS)
    assert sum(c["bot"] != c["expected"] for c in CASES) == 5


def test_generated_files_match_the_cases():
    truth = json.loads((RAW / "ground_truth.json").read_text(encoding="utf-8"))
    conv = json.loads((RAW / "Conversations.json").read_text(encoding="utf-8"))["value"]
    ana = json.loads((RAW / "Analytics.json").read_text(encoding="utf-8"))["value"]
    assert len(truth) == 60
    assert len({r["sessionId"] for r in conv}) == 60
    assert len(ana) == sum(len(c["turns"]) for c in CASES)