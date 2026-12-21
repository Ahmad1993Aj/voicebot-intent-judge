"""Build the synthetic Cognigy-style export from the hand-written cases.

Writes into data/raw/:
  Conversations.json   message log (OData collection "Conversations")
  Analytics.json       NLU result per user input (OData collection "Analytics")
  ground_truth.json    human label per session (only used to evaluate the judge)

The field names follow Cognigy's documented OData v2.4 schema (subset). All values are invented.
Run:  uv run python scripts/build_dataset.py
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset_cases import CASES  # noqa: E402

OUT = ROOT / "data" / "raw"
NS = uuid.UUID("6f1d2a52-0c3a-4d0e-9a53-1f6b7c2f8e10")
PROJECT_ID = "6a1f0c2e9b7d4a3c5e8f1b20"
PROJECT_NAME = "Acme Legal Voicebot (demo)"
ORG = "acme-demo"
CHANNEL = "voiceGateway2"


def hex24(*parts: str) -> str:
    """Deterministic 24-char hex id (looks like a MongoDB ObjectId)."""
    return hashlib.md5("|".join(parts).encode()).hexdigest()[:24]


def iso(ts: datetime) -> str:
    return ts.strftime("%Y-%m-%dT%H:%M:%S.") + f"{ts.microsecond // 1000:03d}Z"


def conv_record(session: str, contact: str, input_id: str, ts: datetime, *, kind: str, text: str | None) -> dict:
    is_input = kind == "input"
    return {
        "id": hex24("conv", session, input_id, kind, iso(ts)),
        "projectId": PROJECT_ID,
        "projectName": PROJECT_NAME,
        "inputId": input_id,
        "sessionId": session,
        "contactId": contact,
        "organisation": ORG,
        "inputText": text,
        "inputData": "{}",
        "type": kind,
        "source": "user" if is_input else "bot",
        "timestamp": iso(ts),
        "flowName": "Intent Routing",
        "channel": CHANNEL,
        "inHandoverRequest": False,
        "inHandoverConversation": False,
        "endpointName": "Voice Gateway",
        "snapshotName": "Release 1.0",
        "isMasked": False,
        "targetType": None,
    }


def analytics_record(session: str, contact: str, input_id: str, ts: datetime, text: str, intent: str | None, score: float) -> dict:
    return {
        "id": hex24("ana", session, input_id),
        "organisation": ORG,
        "projectId": PROJECT_ID,
        "flowReferenceId": "3b9c8a4e-6d2f-4f0a-8c51-0d7e2a9b1f64",
        "contactId": contact,
        "sessionId": session,
        "inputId": input_id,
        "inputText": text,
        "inputData": "{}",
        "state": "default",
        "mode": "TextOnly",
        "userType": "external",
        "channel": CHANNEL,
        "flowLanguage": "en-US",
        "intent": intent,
        "intentScore": score,
        "timestamp": iso(ts),
        "executionTime": 38 + int(score * 20),
    }


def main() -> None:
    rng = random.Random(7)
    cases = CASES[:]
    rng.shuffle(cases)  # interleave intents over time

    base = datetime(2026, 11, 2, 8, 10, tzinfo=timezone.utc)
    conversations: list[dict] = []
    analytics: list[dict] = []
    truth: dict[str, str] = {}

    for i, case in enumerate(cases):
        session = f"session-{uuid.uuid5(NS, case['key'])}"
        contact = hex24("contact", case["key"])
        start = base + timedelta(days=i // 6, minutes=(i % 6) * 97 + rng.randint(0, 20))
        truth[session] = case["expected"]

        t = start
        conversations.append(conv_record(session, contact, hex24("greet", session), t, kind="output", text=None))
        turns = case["turns"]
        for k, text in enumerate(turns):
            t += timedelta(seconds=rng.randint(6, 14))
            input_id = hex24("input", session, str(k))
            last = k == len(turns) - 1
            intent = case["bot"] if last else None
            score = case["score"] if last else case.get("first_score", 0.4)
            conversations.append(conv_record(session, contact, input_id, t, kind="input", text=text))
            analytics.append(analytics_record(session, contact, input_id, t, text, intent, score))
            t += timedelta(seconds=1)
            conversations.append(conv_record(session, contact, input_id, t, kind="output", text=None))

    wrap = lambda name, rows: {  # noqa: E731
        "@odata.context": f"https://odata-demo.example.invalid/v2.4/$metadata#{name}",
        "value": rows,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "Conversations.json").write_text(json.dumps(wrap("Conversations", conversations), indent=1), encoding="utf-8")
    (OUT / "Analytics.json").write_text(json.dumps(wrap("Analytics", analytics), indent=1), encoding="utf-8")
    (OUT / "ground_truth.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")

    wrong = sum(1 for c in cases if c["bot"] != c["expected"])
    print(f"{len(cases)} calls, {len(conversations)} conversation records, {len(analytics)} analytics records")
    print(f"designed bot errors: {wrong}")


if __name__ == "__main__":
    main()