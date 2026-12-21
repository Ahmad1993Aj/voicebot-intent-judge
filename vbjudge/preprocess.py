"""Text preprocessing for noisy ASR transcripts.

Steps: strip noise tags, drop filler words, collapse stutters, mask personal data,
normalise whitespace and sentence shape. Personal data is masked *before* any text is sent
to an external LLM.
"""

from __future__ import annotations

import re
import unicodedata

NOISE_TAG = re.compile(r"\[(?:inaudible|noise|crosstalk|silence|music)[^\]]*\]|<[^>]{1,30}>", re.I)
FILLER = re.compile(r"\b(?:u+h+m*|u+m+|e+r+m*|h+m+)\b", re.I)
STUTTER = re.compile(r"\b(\w+)(?:\s+\1\b)+", re.I)
QUESTION_START = re.compile(
    r"^(?:what|how|why|can|could|do|does|did|is|are|would|will|has|have|who|where|when|which)\b", re.I
)

# Order matters: more specific patterns first so phone numbers do not swallow ids.
PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("POLICY_NO", re.compile(r"\bLP[-\s]?\d{5,8}\b", re.I)),
    ("CLAIM_NO", re.compile(r"\bC[-\s]?\d{5,8}\b")),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){3,7}(?:\s?[A-Z0-9]{1,4})?\b")),
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")),
    ("PHONE", re.compile(r"(?<![\w<])\+?\d[\d\s/().-]{7,}\d(?![\w>])")),
]


def mask_pii(text: str) -> tuple[str, list[str]]:
    """Replace personal data with placeholders. Returns (masked_text, kinds_found)."""
    found: list[str] = []
    for kind, pattern in PII_PATTERNS:
        text, n = pattern.subn(f"<{kind}>", text)
        if n:
            found.append(kind)
    return text, found


def clean_text(text: str) -> tuple[str, list[str]]:
    """Clean one utterance. Returns (clean_text, pii_kinds_masked)."""
    text = unicodedata.normalize("NFKC", text or "")
    text = NOISE_TAG.sub(" ", text)
    text, pii = mask_pii(text)
    text = FILLER.sub(" ", text)
    text = STUTTER.sub(r"\1", text)
    text = re.sub(r"\s+", " ", text).strip(" ,;")
    text = re.sub(r"\s+([,.;:?!])", r"\1", text)
    if text:
        text = text[0].upper() + text[1:]
        if text[-1] not in ".?!":
            text += "?" if QUESTION_START.match(text) else "."
    return text, pii


def preprocess_calls(calls: list[dict]) -> list[dict]:
    """Add `clean_turns`, `clean_text` and `pii_masked` to every extracted call."""
    out = []
    for call in calls:
        clean_turns, kinds = [], []
        for turn in call["turns"]:
            cleaned, pii = clean_text(turn["text"])
            clean_turns.append(cleaned)
            kinds.extend(k for k in pii if k not in kinds)
        out.append(
            {
                **call,
                "clean_turns": clean_turns,
                "clean_text": " ".join(clean_turns),
                "pii_masked": kinds,
            }
        )
    return out