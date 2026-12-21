"""Smoke tests for the Streamlit app (no network, no API key)."""

import json
from pathlib import Path

import streamlit as st
from streamlit.testing.v1 import AppTest

from vbjudge.judge import LLMJudge

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


def test_app_renders_without_exceptions_and_shows_five_mismatches():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Calls"] == "60"
    assert metrics["Mismatches"].startswith("5")


def test_live_tab_masks_pii_caches_and_enforces_daily_budget(monkeypatch):
    st.cache_resource.clear()  # fresh daily budget and answer cache
    sent = []

    def fake_complete(self, messages):
        sent.append(messages[-1]["content"])
        return json.dumps({"intent": "change_contract", "confidence": 0.9, "reasoning": "test"})

    monkeypatch.setattr(LLMJudge, "_complete", fake_complete)

    at = AppTest.from_file(APP, default_timeout=60)
    at.secrets["LLM_API_KEY"] = "test-key"
    at.secrets["LIVE_DAILY_LIMIT"] = "1"
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.text_area) == 1, f"text areas: {len(at.text_area)}"

    at.text_area[0].set_value("call me on 0176 555 0142 about LP-482913").run()
    assert not at.exception, [e.value for e in at.exception]
    next(b for b in at.button if b.label == "Judge it").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(sent) == 1
    assert "<PHONE>" in sent[0] and "<POLICY_NO>" in sent[0] and "0176" not in sent[0]

    # a different sentence exceeds the shared budget of 1 and is refused without calling the model
    at.text_area[0].set_value("something else entirely").run()
    next(b for b in at.button if b.label == "Judge it").click().run()
    assert len(sent) == 1
    assert any("budget" in w.value.lower() for w in at.warning)