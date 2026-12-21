"""Voicebot Intent Validation with an LLM Judge - Streamlit demo.

Tabs: Dashboard · Mismatch explorer · Try it live · How it works.
Precomputed results come from `uv run python -m vbjudge.run`; the live tab calls the LLM judge on demand
with a shared daily budget so a public deployment cannot burn through the free API quota.
"""

from __future__ import annotations

import datetime as dt
import json
import threading
from pathlib import Path
from urllib.parse import urlparse

import altair as alt
import pandas as pd
import streamlit as st

from vbjudge.config import llm_settings, load_dotenv
from vbjudge.intents import INTENT_BY_ID, INTENTS, label_of
from vbjudge.judge import JUDGE_ERROR, JudgeError, LLMJudge
from vbjudge.preprocess import clean_text

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")  # local runs only; on Streamlit Cloud the key comes from the secrets
RESULTS_DIR = ROOT / "data" / "results"
ACCENT = "#e4572e"

st.set_page_config(page_title="Voicebot Intent Validation · LLM Judge", page_icon="🎙️", layout="wide")


# --------------------------------------------------------------------------- helpers
def _secrets() -> dict:
    try:
        return dict(st.secrets)
    except Exception:  # no secrets file configured
        return {}


def _setting(name: str, default: str) -> str:
    return str(_secrets().get(name) or default)


@st.cache_data(show_spinner=False)
def load_results() -> tuple[dict, pd.DataFrame] | None:
    """Prefer real LLM results; fall back to the dev mock so the app always renders."""
    for name in ("results.json", "results.mock.json"):
        path = RESULTS_DIR / name
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            df = pd.DataFrame(data["rows"])
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df["call"] = df["session_id"].str[-6:]
            df["bot_label"] = df["bot_intent"].map(label_of)
            df["judge_label"] = df["judge_intent"].map(label_of)
            df["expected_label"] = df["expected_intent"].map(label_of)
            df["status"] = df.apply(
                lambda r: "Judge error" if r["judge_intent"] == JUDGE_ERROR else ("⚠ Mismatch" if r["is_mismatch"] else "✓ Match"),
                axis=1,
            )
            return data["summary"], df
    return None


def pct(x: float | None) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:.0%}"


# --------------------------------------------------------------------------- live judge
@st.cache_resource
def _budget() -> dict:
    return {"day": None, "used": 0, "cache": {}, "lock": threading.Lock()}


def _take_budget(limit: int) -> bool:
    b = _budget()
    today = dt.date.today()
    with b["lock"]:
        if b["day"] != today:
            b["day"], b["used"] = today, 0
        if b["used"] >= limit:
            return False
        b["used"] += 1
        return True


def _budget_left(limit: int) -> int:
    b = _budget()
    return limit if b["day"] != dt.date.today() else max(0, limit - b["used"])


@st.cache_resource
def _live_judge(api_key: str, base_url: str, model: str, effort: str | None) -> LLMJudge:
    return LLMJudge(api_key, base_url, model, rpm=0, cache_path=None, timeout=45, max_retries=3, reasoning_effort=effort)


EXAMPLES = [
    ("I'd like to stop the extra coverage for my second car but keep everything else", "cancel_contract"),
    ("my bank charged me twice this month what is going on with my premium", "update_bank_details"),
    ("my lawyer says you have to register the dispute I have with my landlord", "lawyer_request"),
]


def _load_example(text: str, bot: str) -> None:
    st.session_state["live_text"] = text
    st.session_state["live_bot"] = label_of(bot)


# --------------------------------------------------------------------------- page
loaded = load_results()
if loaded is None:
    st.error("No results found. Run `uv run python -m vbjudge.run --judge mock` (or `--judge llm`) first.")
    st.stop()
summary, df = loaded

st.title("🎙️ Voicebot Intent Validation · LLM Judge")
st.caption(
    "A voicebot's NLU routes callers by intent and gets similar-sounding requests wrong. An LLM judge re-reads every call, "
    "and the disagreements become a mismatch report. · Fictional insurer, synthetic calls."
)
if summary["is_mock"]:
    st.warning(
        "**Development data.** These results come from a mock judge, not from an LLM. "
        "Run `uv run python -m vbjudge.run --judge llm` with an API key and commit `data/results/results.json`.",
        icon="⚠️",
    )

ordered = [i.label for i in INTENTS]
extra = sorted((set(df["bot_label"]) | set(df["judge_label"])) - set(ordered))
ordered += [x for x in extra if x not in ordered]

with st.sidebar:
    st.header("Filter")
    chosen = st.multiselect("Intent (bot or judge)", options=ordered, placeholder="All intents")
    show = st.radio("Show", ["All calls", "Mismatches only", "Matches only"])
    st.divider()
    st.caption(f"Judge: `{summary['judge']}`")
    st.caption(f"Results generated {summary['generated_at'][:16].replace('T', ' ')} UTC")
    repo = _setting("REPO_URL", "")
    if repo:
        st.link_button("Source code on GitHub", repo)

f = df.copy()
if chosen:
    f = f[f["bot_label"].isin(chosen) | f["judge_label"].isin(chosen)]
if show == "Mismatches only":
    f = f[f["is_mismatch"]]
elif show == "Matches only":
    f = f[f["status"] == "✓ Match"]
f = f.sort_values(["is_mismatch", "timestamp"], ascending=[False, True]).reset_index(drop=True)  # mismatches first

tab_dash, tab_explore, tab_live, tab_how = st.tabs(["📊 Dashboard", "🔎 Mismatch explorer", "⚡ Try it live", "🧭 How it works"])

# --------------------------------------------------------------------------- dashboard
with tab_dash:
    n = len(f)
    mism = int(f["is_mismatch"].sum()) if n else 0
    labelled = f[f["expected_intent"].notna()]
    bot_acc = labelled["bot_correct"].astype(float).mean() if len(labelled) else None
    judged = labelled[labelled["judge_intent"] != JUDGE_ERROR]
    judge_acc = judged["judge_correct"].astype(float).mean() if len(judged) else None

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Calls", n)
    c2.metric("Mismatches", f"{mism} · {mism / n:.1%}" if n else "0")
    c3.metric("Bot accuracy*", pct(bot_acc))
    c4.metric("Judge accuracy*", pct(judge_acc))
    c5.metric("Calls with masked PII", int(f["pii_masked"].map(bool).sum()) if n else 0)
    st.caption("*Against the hand-written labels of this synthetic data set (60 calls). It illustrates the method, it is not a benchmark.")

    if n == 0:
        st.info("No calls match the current filter.")
    else:
        left, right = st.columns([2, 3])
        with left:
            st.subheader("Mismatches by bot decision")
            m = f[f["is_mismatch"]].groupby("bot_label").size().reset_index(name="count")
            if m.empty:
                st.info("No mismatches in this selection.")
            else:
                st.altair_chart(
                    alt.Chart(m).mark_bar(color=ACCENT).encode(
                        x=alt.X("count:Q", title="Mismatching calls", axis=alt.Axis(tickMinStep=1)),
                        y=alt.Y("bot_label:N", sort="-x", title=None),
                        tooltip=["bot_label", "count"],
                    ).properties(height=max(120, 40 * len(m))),
                    width="stretch",
                )
        with right:
            st.subheader("Bot decision vs. judge decision")
            ct = f.groupby(["bot_label", "judge_label"]).size().reset_index(name="n")
            ct["kind"] = (ct["bot_label"] == ct["judge_label"]).map({True: "match", False: "mismatch"})
            order = [o for o in ordered if o in set(ct["bot_label"]) | set(ct["judge_label"])]
            base = alt.Chart(ct).encode(
                x=alt.X("judge_label:N", sort=order, title="Judge decision", axis=alt.Axis(labelAngle=-40)),
                y=alt.Y("bot_label:N", sort=order, title="Bot decision"),
            )
            ok = base.transform_filter(alt.datum.kind == "match").mark_rect().encode(
                color=alt.Color("n:Q", scale=alt.Scale(scheme="blues", domain=[0, max(int(ct["n"].max()), 1)]), legend=None)
            )
            bad = base.transform_filter(alt.datum.kind == "mismatch").mark_rect(color=ACCENT)
            txt = base.mark_text(fontSize=11).encode(
                text="n:Q",
                color=alt.condition("datum.kind == 'mismatch' || datum.n >= 4", alt.value("white"), alt.value("#222")),
            )
            st.altair_chart((ok + bad + txt).properties(height=420), width="stretch")
            st.caption("Blue: bot and judge agree. Orange: they disagree.")

# --------------------------------------------------------------------------- explorer
with tab_explore:
    st.subheader("Calls")
    if f.empty:
        st.info("No calls match the current filter.")
    else:
        view = f[["call", "timestamp", "clean_text", "bot_label", "bot_score", "judge_label", "judge_confidence", "status"]]
        event = st.dataframe(
            view,
            hide_index=True,
            width="stretch",
            height=330,
            on_select="rerun",
            selection_mode="single-row",
            column_config={
                "call": "Call",
                "timestamp": st.column_config.DatetimeColumn("Time", format="DD MMM, HH:mm"),
                "clean_text": st.column_config.TextColumn("Caller (cleaned)", width="large"),
                "bot_label": "Bot decision",
                "bot_score": st.column_config.NumberColumn("Bot score", format="%.2f"),
                "judge_label": "Judge decision",
                "judge_confidence": st.column_config.NumberColumn("Judge conf.", format="%.2f"),
                "status": "Status",
            },
        )
        picked = event.selection.rows
        if picked:
            row, note = f.iloc[picked[0]], None
        else:
            mm = f[f["is_mismatch"]]
            row = mm.iloc[0] if len(mm) else f.iloc[0]
            note = "Showing the first mismatch. Click any row above to inspect another call."

        st.divider()
        st.subheader(f"Call …{row['call']}")
        if note:
            st.caption(note)
        a, b = st.columns(2)
        with a, st.container(border=True):
            st.markdown("**What the caller said** (speech-to-text)")
            for i, t in enumerate(row["turns_raw"], 1):
                st.text(f"Turn {i}: {t}")
            st.markdown("**After preprocessing** (what the judge sees)")
            for i, t in enumerate(row["turns_clean"], 1):
                st.text(f"Turn {i}: {t}")
            if row["pii_masked"]:
                st.caption("Masked before judging: " + ", ".join(row["pii_masked"]))
        with b, st.container(border=True):
            st.markdown(f"**Bot decision:** {row['bot_label']} · score {row['bot_score']:.2f}")
            st.markdown(f"**Judge decision:** {row['judge_label']} · confidence {row['judge_confidence']:.2f}")
            if row["is_mismatch"]:
                st.error("Bot and judge disagree", icon="⚠️")
            elif row["status"] == "✓ Match":
                st.success("Bot and judge agree", icon="✅")
            st.markdown("**Judge reasoning**")
            st.write(row["judge_reasoning"])
            if pd.notna(row["expected_intent"]):
                st.caption(f"Hand-written label of the data set: {row['expected_label']}")

# --------------------------------------------------------------------------- live
with tab_live:
    cfg = llm_settings(_secrets())
    daily_limit = int(_setting("LIVE_DAILY_LIMIT", "40"))
    session_limit = int(_setting("LIVE_SESSION_LIMIT", "6"))
    st.subheader("Judge your own sentence")
    st.write("Type what a caller might say, tell the app what the bot decided, and let the LLM judge re-classify it.")

    if not cfg["api_key"]:
        st.info("Live mode is switched off on this deployment (no API key configured). The precomputed tabs work as usual.")
    else:
        host = urlparse(cfg["base_url"]).netloc
        st.caption(
            f"Your text is sent to `{host}` (model `{cfg['model']}`) after phone numbers, e-mails, IBANs and ids are masked. "
            "Please don't enter real personal data. "
            f"Shared daily budget: {_budget_left(daily_limit)} of {daily_limit} judgements left."
        )

    st.write("Examples:")
    cols = st.columns(len(EXAMPLES))
    for col, (text, bot) in zip(cols, EXAMPLES):
        col.button(text, on_click=_load_example, args=(text, bot), width="stretch", key=f"ex_{bot}")

    text = st.text_area("Caller says", key="live_text", max_chars=300, height=90, placeholder="e.g. I don't want to cancel, I only want to drop one module")
    bot_label = st.selectbox("Bot decided", [i.label for i in INTENTS], key="live_bot")
    go = st.button("Judge it", type="primary", disabled=not cfg["api_key"] or not text.strip())

    if go:
        cleaned, kinds = clean_text(text)
        bot_id = next(i.id for i in INTENTS if i.label == bot_label)
        used = st.session_state.get("live_n", 0)
        cache = _budget()["cache"]
        result, problem = cache.get(cleaned), None
        if result is None:
            if used >= session_limit:
                problem = f"You reached the limit of {session_limit} live judgements for this session."
            elif not _take_budget(daily_limit):
                problem = "Today's shared live budget is used up. Please come back tomorrow, or browse the precomputed calls."
            else:
                try:
                    with st.spinner("Asking the judge…"):
                        result = _live_judge(cfg["api_key"], cfg["base_url"], cfg["model"], cfg["reasoning_effort"]).judge([cleaned])
                    cache[cleaned] = result
                    st.session_state["live_n"] = used + 1
                except JudgeError as exc:
                    problem = f"The judge could not be reached ({exc}). Please try again later."
        if problem:
            st.warning(problem)
        elif result:
            with st.container(border=True):
                st.markdown(f"**After preprocessing:** {cleaned}")
                if kinds:
                    st.caption("Masked: " + ", ".join(kinds))
                x, y = st.columns(2)
                x.metric("Bot decision", label_of(bot_id))
                y.metric("Judge decision", label_of(result["intent"]), f"confidence {result['confidence']:.2f}", delta_color="off")
                if result["intent"] == JUDGE_ERROR:
                    st.warning("The model did not return a usable answer.")
                elif result["intent"] != bot_id:
                    st.error("Mismatch: the judge disagrees with the bot.", icon="⚠️")
                else:
                    st.success("Match: the judge agrees with the bot.", icon="✅")
                st.write(result["reasoning"])

# --------------------------------------------------------------------------- how it works
with tab_how:
    st.subheader("Pipeline")
    st.graphviz_chart(
        """
        digraph G {
          rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#f4f1ec", color="#999999", fontname="Helvetica"];
          odata [label="Cognigy OData\\nConversations + Analytics"];
          ext   [label="1 Extract\\njoin text and\\nbot intent"];
          pre   [label="2 Preprocess\\nclean ASR noise\\nmask personal data"];
          judge [label="3 LLM judge\\nfew-shot, blind to\\nthe bot decision", fillcolor="#fde3d9"];
          rep   [label="4 Mismatch report\\nCSV · Markdown · JSON"];
          dash  [label="Dashboard"];
          odata -> ext -> pre -> judge -> rep -> dash;
        }
        """
    )
    st.markdown(
        """
**Why this works**
- **The judge is blind.** It never sees the bot's decision, so it cannot just agree with it.
- **It reads the sentence, not keywords.** The prompt contains the intent catalog as a rubric and eight worked examples, including traps such as *"cancel one module"* (a contract change, not a cancellation).
- **Personal data is masked first.** Policy and claim numbers, phone numbers, e-mails and IBANs never reach the model.
- **Precomputed first, live second.** The dashboard shows results from one offline run. The live tab runs on a small shared daily budget.
- **Bot decisions come from the platform.** In Cognigy, message text sits in `Conversations`, the NLU result (intent and score) in `Analytics`. The extractor joins both on `sessionId` and `inputId`.

**About the data.** The insurer *Acme Legal Protection* is fictional and the 60 calls are hand-written: 12 intents × 5 calls, 5 of them with a deliberately wrong bot decision. The idea comes from professional work; no company data, code, prompts or intent names are used.
        """
    )
    st.subheader("Intent catalog (the judge's rubric)")
    st.dataframe(
        pd.DataFrame([{"Intent": i.id, "Label": i.label, "Meaning": i.description} for i in INTENTS]),
        hide_index=True,
        width="stretch",
    )
