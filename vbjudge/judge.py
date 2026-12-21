"""LLM judge: classifies the caller's intent from the transcript, *blind* to the bot's decision.

Few-shot prompting: a rubric (the intent catalog) plus worked examples as chat turns.
Works with any OpenAI-compatible endpoint; only the standard library is used for HTTP.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from .intents import INTENT_IDS, INTENTS, OTHER

PROMPT_VERSION = "v1"
JUDGE_ERROR = "judge_error"


class JudgeError(RuntimeError):
    """Raised when the LLM endpoint cannot give a usable answer."""


def _catalog_text() -> str:
    lines = [f"- {i.id}: {i.description}" for i in INTENTS]
    lines.append(f"- {OTHER}: none of the above, unrelated, or not understandable.")
    return "\n".join(lines)


SYSTEM_PROMPT = (
    "You are a quality-assurance judge for the voicebot of a legal protection insurer. "
    "You read the transcript of what a caller said (speech-to-text, so it can contain "
    "fillers and recognition errors) and decide the caller's PRIMARY intent.\n\n"
    "Intent catalog:\n" + _catalog_text() + "\n\n"
    "Rules:\n"
    "1. Decide by what the caller wants to achieve, not by single keywords. Words like "
    "'cancel', 'lawyer', 'claim', 'case', 'bank' or 'accident' can appear in many intents.\n"
    "2. Pay attention to negations and to the caller's actual request ('I don't want to X, I want Y').\n"
    "3. If there are several turns, the later turns clarify the earlier ones.\n"
    "4. Placeholders like <POLICY_NO> or <PHONE> are masked personal data; ignore them.\n"
    "5. Answer with ONE JSON object and nothing else: "
    '{"intent": "<id from the catalog>", "confidence": <0.0-1.0>, "reasoning": "<max 2 short sentences>"}'
)

# Worked examples. None of them is part of the test calls.
FEW_SHOTS: list[tuple[list[str], dict]] = [
    (
        ["I want to cancel the legal protection add on for my car not the whole policy"],
        {"intent": "change_contract", "confidence": 0.93,
         "reasoning": "Only one module is removed, the contract stays. That is a change, not a cancellation."},
    ),
    (
        ["my husband was in a bike accident yesterday and we need to start a case"],
        {"intent": "report_claim", "confidence": 0.95,
         "reasoning": "The caller wants to open a new case after an accident."},
    ),
    (
        ["will you pay if my neighbour takes me to court over the hedge"],
        {"intent": "coverage_check", "confidence": 0.9,
         "reasoning": "The caller asks whether the insurer would pay; no case is opened yet."},
    ),
    (
        ["the lawyer you assigned has not contacted me so where does my case stand"],
        {"intent": "claim_status", "confidence": 0.88,
         "reasoning": "The caller wants progress on an existing case, the lawyer is only context."},
    ),
    (
        ["I need a new I-BAN on file my old bank closed my account"],
        {"intent": "update_bank_details", "confidence": 0.94,
         "reasoning": "The payment account has to be replaced."},
    ),
    (
        ["I got an invoice with a higher amount than last year"],
        {"intent": "premium_question", "confidence": 0.9,
         "reasoning": "A question about the premium amount."},
    ),
    (
        ["I want to talk to a person"],
        {"intent": "complaint_or_agent", "confidence": 0.96,
         "reasoning": "The caller asks for a human agent."},
    ),
    (
        ["what is the weather like in Berlin"],
        {"intent": "other", "confidence": 0.97,
         "reasoning": "Unrelated to insurance."},
    ),
]


def format_transcript(turns: list[str]) -> str:
    return "Caller transcript:\n" + "\n".join(f"Turn {i}: {t}" for i, t in enumerate(turns, 1))


def build_messages(turns: list[str]) -> list[dict]:
    """System rubric + few-shot examples as chat turns + the call to judge."""
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for shot_turns, answer in FEW_SHOTS:
        messages.append({"role": "user", "content": format_transcript(shot_turns)})
        messages.append({"role": "assistant", "content": json.dumps(answer)})
    messages.append({"role": "user", "content": format_transcript(turns)})
    return messages


def parse_judge_output(raw: str) -> dict:
    """Extract and validate the JSON answer. Raises ValueError if it is unusable."""
    match = re.search(r"\{.*\}", raw or "", re.S)
    if not match:
        raise ValueError("no JSON object in model output")
    data = json.loads(match.group(0))
    intent = str(data.get("intent", "")).strip().lower()
    if intent not in INTENT_IDS and intent != OTHER:
        raise ValueError(f"unknown intent {intent!r}")
    try:
        confidence = max(0.0, min(1.0, float(data.get("confidence", 0.0))))
    except (TypeError, ValueError):
        confidence = 0.0
    return {
        "intent": intent,
        "confidence": round(confidence, 3),
        "reasoning": str(data.get("reasoning", "")).strip(),
    }


class LLMJudge:
    """Judge backed by an OpenAI-compatible chat-completions endpoint."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        *,
        rpm: float = 8,
        cache_path: str | Path | None = None,
        timeout: int = 90,
        max_retries: int = 5,
        reasoning_effort: str | None = None,
    ) -> None:
        if not api_key:
            raise JudgeError("No API key configured (set LLM_API_KEY).")
        self.api_key, self.base_url, self.model = api_key, base_url.rstrip("/"), model
        self.rpm, self.timeout, self.max_retries = rpm, timeout, max_retries
        self.reasoning_effort = reasoning_effort
        self.cache_path = Path(cache_path) if cache_path else None
        self._cache: dict[str, dict] = {}
        self._last_call = 0.0
        if self.cache_path and self.cache_path.exists():
            self._cache = json.loads(self.cache_path.read_text(encoding="utf-8"))

    # -- public ------------------------------------------------------------------
    @property
    def name(self) -> str:
        return self.model

    def judge(self, turns: list[str]) -> dict:
        """Judge one call. Returns intent, confidence, reasoning, cached flag."""
        key = hashlib.sha256(f"{self.model}|{PROMPT_VERSION}|{json.dumps(turns)}".encode()).hexdigest()
        if key in self._cache:
            return {**self._cache[key], "cached": True}

        last_error = "unknown error"
        for attempt in range(2):  # one retry if the answer is not valid JSON
            raw = self._complete(build_messages(turns))
            try:
                result = parse_judge_output(raw)
                break
            except (ValueError, json.JSONDecodeError) as exc:
                last_error = f"unparseable answer ({exc})"
        else:
            return {"intent": JUDGE_ERROR, "confidence": 0.0, "reasoning": last_error, "cached": False}

        self._cache[key] = result
        self._save_cache()
        return {**result, "cached": False}

    # -- internals ---------------------------------------------------------------
    def _save_cache(self) -> None:
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self._cache, indent=1), encoding="utf-8")

    def _pace(self) -> None:
        if self.rpm and self.rpm > 0:
            wait = self._last_call + 60.0 / self.rpm - time.monotonic()
            if wait > 0:
                time.sleep(wait)

    def _complete(self, messages: list[dict]) -> str:
        payload: dict = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": 1500}
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "voicebot-intent-judge/1.0",  # some gateways reject the default urllib agent
        }
        for attempt in range(self.max_retries):
            self._pace()
            self._last_call = time.monotonic()
            req = urllib.request.Request(f"{self.base_url}/chat/completions", data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
                    data = json.loads(resp.read().decode("utf-8"))
                content = (data["choices"][0]["message"].get("content") or "").strip()
                if not content:
                    raise JudgeError("empty model answer (raise max_tokens or lower reasoning effort)")
                return content
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:300]
                if exc.code == 429 or exc.code >= 500:
                    retry_after = exc.headers.get("Retry-After")
                    delay = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else min(60, 3 * 2**attempt)
                    time.sleep(delay)
                    continue
                raise JudgeError(f"HTTP {exc.code}: {detail}") from exc
            except urllib.error.URLError as exc:
                time.sleep(min(30, 2 * 2**attempt))
                last = exc
                if attempt == self.max_retries - 1:
                    raise JudgeError(f"network error: {last.reason}") from exc
        raise JudgeError("rate limit or server errors persisted after retries")


class OracleMockJudge:
    """DEV/TEST ONLY. Returns the human label for known transcripts without calling any LLM.

    Lets the pipeline and the dashboard run end-to-end without an API key. Its output is
    labelled as a mock everywhere and is never presented as an LLM result.
    """

    name = "mock-oracle (no LLM called)"

    def __init__(self, oracle: dict[str, str]) -> None:
        self.oracle = oracle

    def judge(self, turns: list[str]) -> dict:
        intent = self.oracle.get(" ".join(turns), OTHER)
        return {
            "intent": intent,
            "confidence": 1.0,
            "reasoning": "MOCK result for development. Run the pipeline with a real API key to get LLM output.",
            "cached": False,
        }