"""Extraction of call data from Cognigy's OData analytics endpoint (or an offline export).

Cognigy keeps the *text* of a message in the `Conversations` collection and the *intent the
NLU found* in the `Analytics` collection. Both share `sessionId` and `inputId`, so a call is
rebuilt by joining the two.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Callable

ODATA_VERSION = "v2.4"
NO_INTENT = "none"


def load_odata_value(path: str | Path) -> list[dict]:
    """Read an OData JSON document and return its `value` list."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return payload["value"] if isinstance(payload, dict) else payload


def build_calls(conversations: list[dict], analytics: list[dict]) -> list[dict]:
    """Join Conversations and Analytics records into one dict per call (session).

    Only end-user inputs are kept (`type == "input"`, `source == "user"`). The bot's routing
    decision is the intent of the last user turn for which the NLU found an intent.
    """
    intent_by_input = {a["inputId"]: a for a in analytics if a.get("inputId")}

    by_session: dict[str, list[dict]] = defaultdict(list)
    for rec in conversations:
        if rec.get("type") == "input" and rec.get("source") == "user" and rec.get("inputText"):
            by_session[rec["sessionId"]].append(rec)

    calls = []
    for session_id, records in by_session.items():
        records.sort(key=lambda r: r["timestamp"])
        turns = []
        for rec in records:
            ana = intent_by_input.get(rec["inputId"], {})
            turns.append(
                {
                    "input_id": rec["inputId"],
                    "text": rec["inputText"],
                    "intent": ana.get("intent"),
                    "intent_score": ana.get("intentScore"),
                    "timestamp": rec["timestamp"],
                }
            )
        decided = [t for t in turns if t["intent"]]
        last = decided[-1] if decided else None
        calls.append(
            {
                "session_id": session_id,
                "timestamp": turns[0]["timestamp"],
                "channel": records[0].get("channel"),
                "project": records[0].get("projectName"),
                "turns": turns,
                "bot_intent": last["intent"] if last else NO_INTENT,
                "bot_score": last["intent_score"] if last else None,
            }
        )
    calls.sort(key=lambda c: c["timestamp"])
    return calls


def extract_from_files(raw_dir: str | Path) -> list[dict]:
    """Offline mode: read `Conversations.json` and `Analytics.json` exported in OData format."""
    raw = Path(raw_dir)
    return build_calls(
        load_odata_value(raw / "Conversations.json"),
        load_odata_value(raw / "Analytics.json"),
    )


# --------------------------------------------------------------------------- live endpoint


def _http_get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "vbjudge/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 - https URL built by us
        return json.loads(resp.read().decode("utf-8"))


def fetch_collection(
    base_url: str,
    api_key: str,
    collection: str,
    *,
    since: str | None = None,
    page_size: int = 1000,
    max_pages: int = 1000,
    fetch_json: Callable[[str], dict] = _http_get_json,
) -> list[dict]:
    """Download a whole OData collection with keyset pagination on `timestamp`.

    Cognigy recommends keyset pagination (`$filter=timestamp gt ...`) over large `$skip`
    values. Records that share the exact timestamp of a page boundary could be skipped;
    use a small `page_size` overlap-free window if that matters for your data.
    """
    records: list[dict] = []
    last_ts = since
    for _ in range(max_pages):
        params = {"$top": str(page_size), "$orderby": "timestamp asc", "apikey": api_key}
        if last_ts:
            params["$filter"] = f"timestamp gt '{last_ts}'"
        url = f"{base_url.rstrip('/')}/{ODATA_VERSION}/{collection}?" + urllib.parse.urlencode(
            params, quote_via=urllib.parse.quote
        )
        page = fetch_json(url).get("value", [])
        records.extend(page)
        if len(page) < page_size:
            break
        last_ts = page[-1]["timestamp"]
    return records


def extract_from_odata(
    base_url: str, api_key: str, *, since: str | None = None, fetch_json: Callable[[str], dict] = _http_get_json
) -> list[dict]:
    """Live mode: pull Conversations and Analytics from a Cognigy OData endpoint."""
    conv = fetch_collection(base_url, api_key, "Conversations", since=since, fetch_json=fetch_json)
    ana = fetch_collection(base_url, api_key, "Analytics", since=since, fetch_json=fetch_json)
    return build_calls(conv, ana)