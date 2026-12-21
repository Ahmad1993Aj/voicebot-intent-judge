import http.server
import json
import threading
import urllib.request

import pytest

from vbjudge.config import DEFAULT_BASE_URL, DEFAULT_MODEL, llm_settings
from vbjudge.judge import FEW_SHOTS, JUDGE_ERROR, JudgeError, LLMJudge, build_messages, parse_judge_output

GOOD = '{"intent": "claim_status", "confidence": 0.8, "reasoning": "ok"}'


# ------------------------------------------------------------------ parsing
def test_parse_judge_output_accepts_json_with_surrounding_text():
    raw = 'Sure!\n```json\n{"intent": "Change_Contract", "confidence": 1.4, "reasoning": " ok "}\n```'
    out = parse_judge_output(raw)
    assert out == {"intent": "change_contract", "confidence": 1.0, "reasoning": "ok"}


@pytest.mark.parametrize("raw", ["no json here", '{"intent": "banana", "confidence": 0.5}'])
def test_parse_judge_output_rejects_bad_answers(raw):
    with pytest.raises(ValueError):
        parse_judge_output(raw)


# ------------------------------------------------------------------ prompt
def test_messages_are_few_shot_chat_turns():
    msgs = build_messages(["I want to cancel"])
    assert msgs[0]["role"] == "system"
    assert [m["role"] for m in msgs[1:]] == ["user", "assistant"] * len(FEW_SHOTS) + ["user"]
    assert "Turn 1: I want to cancel" in msgs[-1]["content"]
    # the judge must never see the bot's decision
    assert "bot" not in msgs[-1]["content"].lower()


def test_few_shot_examples_do_not_leak_test_calls():
    from dataset_cases import CASES

    shots = {" ".join(t).lower() for t, _ in FEW_SHOTS}
    tests = {" ".join(c["turns"]).lower() for c in CASES}
    assert not shots & tests


# ------------------------------------------------------------------ cache and errors (model call faked)
def test_llm_judge_caches_answers(tmp_path, monkeypatch):
    calls = []

    def fake_complete(self, messages):
        calls.append(1)
        return '{"intent": "premium_question", "confidence": 0.9, "reasoning": "x"}'

    monkeypatch.setattr(LLMJudge, "_complete", fake_complete)
    cache = tmp_path / "c.json"
    first = LLMJudge("k", "https://x/v1", "m", rpm=0, cache_path=cache).judge(["why is it so expensive"])
    again = LLMJudge("k", "https://x/v1", "m", rpm=0, cache_path=cache).judge(["why is it so expensive"])
    assert first["cached"] is False and again["cached"] is True and len(calls) == 1


def test_llm_judge_reports_error_after_unparseable_answers(monkeypatch):
    monkeypatch.setattr(LLMJudge, "_complete", lambda self, m: "I cannot help with that")
    out = LLMJudge("k", "https://x/v1", "m", rpm=0).judge(["hello"])
    assert out["intent"] == JUDGE_ERROR


# ------------------------------------------------------------------ settings
def test_llm_settings_defaults(monkeypatch):
    for name in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL", "LLM_REASONING_EFFORT"):
        monkeypatch.delenv(name, raising=False)
    s = llm_settings()
    assert s["base_url"] == DEFAULT_BASE_URL and s["model"] == DEFAULT_MODEL and s["api_key"] is None


def test_llm_settings_secrets_win_over_environment(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "from-env")
    assert llm_settings({"LLM_MODEL": "from-secrets"})["model"] == "from-secrets"
    assert llm_settings({})["model"] == "from-env"


# ------------------------------------------------------------------ real HTTP layer against a local fake server
def _ok(text):
    return 200, {}, {"choices": [{"message": {"content": text}}]}


@pytest.fixture
def llm_server(monkeypatch):
    # bypass any system proxy for the local test server
    monkeypatch.setattr(urllib.request, "getproxies", lambda: {})
    monkeypatch.setattr(urllib.request, "_opener", None)
    state = {"script": [], "requests": []}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
            status, headers, payload = state["script"].pop(0)
            data = json.dumps(payload).encode()
            self.send_response(status)
            for key, value in headers.items():
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1", state
    server.shutdown()
    server.server_close()


def test_http_layer_retries_after_429_and_parses_the_answer(llm_server):
    url, state = llm_server
    state["script"] = [(429, {"Retry-After": "0"}, {"error": "rate limit"}), _ok(GOOD)]
    out = LLMJudge("secret", url, "test-model", rpm=0).judge(["where is my case"])
    assert out["intent"] == "claim_status"
    assert len(state["requests"]) == 2
    req = state["requests"][-1]
    assert req["path"] == "/v1/chat/completions"
    assert req["auth"] == "Bearer secret"
    assert req["body"]["model"] == "test-model" and req["body"]["temperature"] == 0


def test_http_layer_raises_on_401_without_retry(llm_server):
    url, state = llm_server
    state["script"] = [(401, {}, {"error": "bad key"})]
    with pytest.raises(JudgeError, match="HTTP 401"):
        LLMJudge("bad-key", url, "m", rpm=0).judge(["hello"])
    assert len(state["requests"]) == 1