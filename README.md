**English** · [العربية](README.ar.md)

# 🎙️ Voicebot Intent Validation with an LLM Judge

A voicebot's NLU routes callers by intent, and it gets *similar-sounding* requests wrong
("I want to cancel the traffic module" is not "cancel my contract"). This project re-reads every call
with an **LLM judge** and turns the disagreements into an automated **mismatch report** and a
**Streamlit dashboard**.

> The idea comes from professional work. This repository is an independent re-build on **fictional
> data**: no company data, code, prompts or intent names are used.

**Live demo:** [https://voicebot-judge.streamlit.app/](https://voicebot-judge.streamlit.app/) · **Stack:** Python 3.12 managed with [uv](https://docs.astral.sh/uv/), Streamlit, Altair, pandas, any OpenAI-compatible LLM API (default: Groq free tier, `openai/gpt-oss-120b`)

**Contents:** [Problem](#the-problem) · [Result](#result) · [How it works](#how-it-works) · [A mismatch, step by step](#a-mismatch-step-by-step) · [Design decisions](#design-decisions) · [The data](#the-data-fictional) · [Intent catalog](#intent-catalog) · [Quick start](#quick-start) · [Deploy](#deploy-on-streamlit-community-cloud-free) · [Testing](#testing) · [Configuration](#configuration) · [Limitations](#limitations) · [Project layout](#project-layout)

## The problem

A voicebot decides what a caller wants (the *intent*) and routes the call accordingly. Its NLU model is trained on
example sentences, so it tends to follow **keywords**: a caller who says "cancel" lands in *Cancel contract*, even if
the sentence is "I don't want to cancel everything, I just want to drop one module". Every such error sends a customer to
the wrong place, and nobody notices unless someone reads the calls.

Reading thousands of calls by hand does not scale. The idea: let an LLM, which reads for *meaning*, act as a second,
independent opinion on every call, and review **only the calls where the two disagree**.

## Result

On the 60 synthetic calls the judge flags **5 mismatches (8.3 %)**, and they are exactly the 5 calls in which the bot's
decision was deliberately wrong. Against the hand-written labels the bot is right in 91.7 % of the calls, the judge in 100 %
(no judge errors, mean confidence 0.96).

This is a demonstration of the method, **not a benchmark**: the calls are short, hand-written and clearly formulated,
and an LLM wrote them. See [Limitations](#limitations).

## How it works

```mermaid
flowchart LR
    A[Cognigy OData<br/>Conversations + Analytics] --> B[1 Extract<br/>join text and bot intent]
    B --> C[2 Preprocess<br/>clean ASR noise, mask PII]
    C --> D[3 LLM judge<br/>few-shot, blind to the bot]
    D --> E[4 Mismatch report<br/>JSON · CSV · Markdown]
    E --> F[Streamlit dashboard]
```

| Step | Module | What happens |
|---|---|---|
| 1 Extract | `vbjudge/extract.py` | Message text lives in Cognigy's `Conversations` collection, the NLU result (intent + score) in `Analytics`. Both are joined on `sessionId` / `inputId`. Works on an offline OData export or on a live endpoint (keyset pagination). |
| 2 Preprocess | `vbjudge/preprocess.py` | Removes noise tags, fillers and stutters; masks policy/claim numbers, phone numbers, e-mails and IBANs **before** anything reaches an external model. |
| 3 Judge | `vbjudge/judge.py` | Rubric (the intent catalog) + 8 worked examples as chat turns. The judge never sees the bot's decision, so it cannot anchor on it. Answers as JSON with intent, confidence and a short reasoning. Retries on rate limits, paces requests, caches answers on disk. |
| 4 Report | `vbjudge/report.py` | Bot decision vs. judge decision per call, mismatch flag, accuracy against hand-written labels, CSV + Markdown report. |
| CLI | `vbjudge/run.py` | `uv run python -m vbjudge.run` runs steps 1 to 4 and writes `data/results/`. |
| UI | `streamlit_app.py` | KPIs, bot-vs-judge heat map, mismatch explorer with call detail, a live "judge your own sentence" box with a shared daily budget. |

## A mismatch, step by step

One of the five real mismatches from `data/results/results.json`:

| Stage | What the pipeline sees |
|---|---|
| **Raw transcript** (speech-to-text) | `um I don't want to cancel everything I just want to drop the traffic module because it's [inaudible] too expensive` |
| **After preprocessing** | `I don't want to cancel everything I just want to drop the traffic module because it's too expensive.` |
| **Bot decision** | *Cancel contract*, score 0.81 (the keyword "cancel" wins) |
| **Judge decision** | *Change contract*, confidence 0.96 |
| **Judge reasoning** | "Caller wants to drop a single module while keeping the rest, which is a contract change." |
| **Verdict** | Mismatch, a review candidate. The hand-written label also says *Change contract*. |

The other four follow the same pattern:

| Caller (cleaned, shortened) | Bot said | Judge says |
|---|---|---|
| "…my bank took the money twice… why was my premium collected two times" | Update bank details | Premium question |
| "…send me the written coverage confirmation… the court needs the paper" | Claim status | Request documents |
| "My lawyer told me to call you to open the case…" | Lawyer request | Report a new claim |
| "…whether my legal expenses insurance would pay for a lawyer" | Report a new claim | Check coverage |

## Design decisions

- **The judge is blind.** It only sees the transcript, never the bot's answer. A judge that sees the bot's decision tends to
  agree with it. The comparison happens afterwards, in `report.py`.
- **Rubric instead of keywords.** The prompt holds the intent catalog with a description per intent and eight worked
  examples as chat turns (few-shot), including traps such as "cancel one module". None of the examples is a test call;
  a unit test checks that.
- **Strict JSON answer.** `{"intent", "confidence", "reasoning"}`. Unusable answers are retried once and then recorded as
  `judge_error`; they never count as mismatches and never crash the run.
- **Personal data is masked before the model call.** Policy and claim numbers, phone numbers, e-mails and IBANs become
  placeholders such as `<PHONE>`. This also protects the public live demo.
- **Precomputed first, live second.** The dashboard shows results of one offline run, so a visit costs no quota. The live tab
  runs on a small shared daily budget, a per-session limit and an answer cache.
- **The API key never reaches the browser.** It lives in `.env` locally (git-ignored) and in the Streamlit secrets when deployed.
- **Standard library for HTTP.** The judge talks to any OpenAI-compatible endpoint with `urllib`, so the pipeline has no
  extra dependency and works with Groq, OpenRouter or Cerebras by changing three settings.
- **Honest mock mode.** `--judge mock` lets you develop without a key, writes a separate `results.mock.json`, and the app
  shows a warning banner whenever it is the data source. It is never presented as LLM output.

## The data (fictional)

*Acme Legal Protection* is an invented insurer. `scripts/dataset_cases.py` holds **60 hand-written calls**:
12 intents × 5 calls, written as speech-to-text transcripts (fillers, `[inaudible]`, stutters, two 2-turn calls, three
calls with personal data). In **5 calls the bot's NLU is deliberately wrong** because a keyword points the wrong way:

| Caller says (shortened) | Bot (keyword) | Correct |
|---|---|---|
| "…my lawyer told me to call you to **open the case**…" | Lawyer request | Report a new claim |
| "…whether my insurance **would pay for a lawyer** after a car accident" | Report a new claim | Check coverage |
| "I don't want to **cancel** everything, I just want to drop the traffic module" | Cancel contract | Change contract |
| "my bank took the money twice… why was my **premium** collected two times" | Update bank details | Premium question |
| "send me the written **coverage confirmation**, the court needs the paper" | Claim status | Request documents |

`scripts/build_dataset.py` writes them in the shape of Cognigy's documented OData v2.4 collections
(`data/raw/Conversations.json`, `data/raw/Analytics.json`, subset of fields, all values invented) plus
`ground_truth.json` (human labels, used only to *evaluate* the judge). The bot decisions are part of the test cases;
no bot is trained or run.

## Intent catalog

The descriptions double as the judge's rubric.

| Intent | Meaning |
|---|---|
| `report_claim` | Open a **new** legal case or dispute, even if a lawyer is already involved |
| `coverage_check` | Is a situation covered, would the insurer pay? No case is opened yet |
| `claim_status` | Progress or outcome of an **existing** case |
| `cancel_contract` | Terminate the **whole** contract |
| `change_contract` | Change tariff, modules, insured persons or sums; dropping one module is a change |
| `update_personal_data` | Address, name, phone, e-mail, date of birth |
| `update_bank_details` | Bank account, IBAN or direct-debit mandate |
| `premium_question` | Amount, increase, invoice, reminder, double or missing collection |
| `request_documents` | Policy copy, certificate, proof of insurance, written coverage confirmation |
| `lawyer_request` | Help finding or choosing a lawyer |
| `deductible_question` | The deductible / excess the caller must pay |
| `complaint_or_agent` | Complaint, escalation, wish to speak to a human |
| `other` | Unrelated or not understandable (judge only) |

## Quick start

```bash
git clone https://github.com/Ahmad1993Aj/voicebot-intent-judge.git
cd voicebot-intent-judge
uv sync                                  # creates .venv from pyproject.toml + uv.lock
uv run pytest -q                         # 35 tests, no network or key needed

# dashboard (shows the committed results)
uv run streamlit run streamlit_app.py
```

### Run the real LLM judge yourself

```bash
cp .env.example .env                     # Windows: copy .env.example .env
# put your key into LLM_API_KEY (free key: console.groq.com)

uv run python -m vbjudge.run --judge llm --limit 5   # smoke test
uv run python -m vbjudge.run --judge llm             # all 60 calls, ~8 requests/minute
```

This writes `data/results/results.json` (+ `mismatch_report.csv` / `.md`). The app prefers it over the
mock file automatically. Commit it, and the deployed dashboard shows real LLM results without spending
any quota at visit time. Answers are cached in `data/cache/`, so re-runs cost nothing and an interrupted run
continues where it stopped.

`--judge mock` is **development only**: it returns the hand-written label without calling any model, writes
`results.mock.json`, and the app shows a warning banner whenever it is the data source.

### Use it with a real Cognigy endpoint

```bash
# set in .env: COGNIGY_ODATA_BASE=https://odata-trial.cognigy.ai  (or your tenant's OData domain)
#              COGNIGY_API_KEY=...                                  (needs the `odata` role)
uv run python -m vbjudge.run --source odata --judge llm
```

Pagination is unit-tested against a fake endpoint, but this path has **not been run against a live Cognigy tenant**.
Check Cognigy's terms before using a trial account for anything public.

## Deploy on Streamlit Community Cloud (free)

1. Push this repo to GitHub (commit `uv.lock`; Community Cloud detects it and installs with uv. Keep only one dependency file, so no `requirements.txt`).
2. [share.streamlit.io](https://share.streamlit.io) → **Create app** → pick the repo, branch `main`, file `streamlit_app.py`.
3. **Advanced settings**: choose **Python 3.12** (the version this project is developed with) and paste into **Secrets** (see `.streamlit/secrets.toml.example`):
   ```toml
   LLM_API_KEY = "your-key"
   LIVE_DAILY_LIMIT = 40
   LIVE_SESSION_LIMIT = 6
   REPO_URL = "https://github.com/Ahmad1993Aj/voicebot-intent-judge"
   ```
   Without `LLM_API_KEY` the app still works; only the live tab is switched off.

**Why a budget?** Free LLM tiers are small and every visitor shares your key. The key stays server-side in the
secrets and never reaches the browser. `LIVE_DAILY_LIMIT` is shared by all visitors, `LIVE_SESSION_LIMIT` caps one
browser session, identical sentences are cached, and personal data is masked before sending. Check the current limits
and data terms of your provider; some free tiers use prompts for training.

## Testing

`uv run pytest -q` runs 35 tests without network access or an API key:

| File | Covers |
|---|---|
| `tests/test_dataset.py` | 60 cases, 5 per intent, exactly 5 wrong bot decisions, generated files match the cases |
| `tests/test_extract.py` | join of text and bot intent, keyset pagination against a fake endpoint |
| `tests/test_preprocess.py` | fillers, noise, stutters, question marks, masking of each personal-data type |
| `tests/test_judge.py` | JSON parsing, prompt layout, no leak of test calls into the few-shot examples, cache, error case, and the real HTTP layer (retry after 429, no retry on 401) against a local fake server |
| `tests/test_report.py` | mismatch flags, accuracy, judge errors not counted as mismatches, CSV/Markdown/JSON output, CLI |
| `tests/test_app.py` | the app renders the 5 mismatches; the live tab masks personal data before the model call and enforces the daily budget |

GitHub Actions (`.github/workflows/tests.yml`) runs the same suite on every push, with `uv sync --locked` so a stale `uv.lock` fails the build.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `LLM_API_KEY` | – | key of any OpenAI-compatible provider |
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` | e.g. OpenRouter or Cerebras |
| `LLM_MODEL` | `openai/gpt-oss-120b` | model id at that provider |
| `LLM_REASONING_EFFORT` | unset | `low` / `medium` / `high` for reasoning models that support it |
| `LIVE_DAILY_LIMIT` | `40` | shared daily budget of the live tab (Streamlit secret) |
| `LIVE_SESSION_LIMIT` | `6` | live judgements per browser session (Streamlit secret) |
| `REPO_URL` | – | shows a "Source code" button in the sidebar (Streamlit secret) |

## Limitations

- 60 hand-written calls illustrate the method; the accuracy figures are **not a benchmark**. A judge that agrees with all labels on clear, short calls says little about messy real traffic.
- The judge's rubric and examples are written for this catalog. A production setup would validate the judge against a larger human-labelled sample.
- An LLM judge can be wrong too. A mismatch is a *review candidate*, not a verdict.
- The judge is a free-tier model that can change or disappear; results are precomputed for that reason.
- The live Cognigy extraction path is covered by unit tests with a fake endpoint only.

## What I would do next

- Validate the judge on a larger, messier, human-labelled sample and report precision and recall of the mismatch flag.
- Add a second judge model and flag calls on which the judges disagree with each other.
- Track the mismatch rate per intent over time to spot NLU regressions after a retraining.

## Project layout

```
vbjudge/            pipeline: config, intents, extract, preprocess, judge, report, run (CLI)
streamlit_app.py    dashboard + live judge
scripts/            dataset_cases.py (the 60 calls), build_dataset.py
data/raw/           synthetic Cognigy-style export + ground truth
data/results/       pipeline output the app reads
tests/              pytest suite
.github/workflows/  CI (uv sync --locked, pytest)
pyproject.toml      dependencies and pytest config (managed with uv)
uv.lock             locked versions
README.ar.md        Arabic version of this README
docs/               project explanation in German
```

MIT License.
