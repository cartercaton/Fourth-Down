import os

import streamlit as st

from utils import load_bundle, load_csv, sidebar_footer

st.set_page_config(page_title="AI Analyst · Fourth Down", page_icon="🤖", layout="wide")
st.title("🤖 AI Analyst")
st.markdown(
    "Ask about the model, the metrics, or this week's games. The assistant answers **from this app's actual results**: "
    "the validation tables, feature importance, backtest, and this week's slate. It does not use outside betting tips."
)


def get_key():
    try:
        return st.secrets["OPENAI_API_KEY"]
    except Exception:
        return os.environ.get("OPENAI_API_KEY")


def get_model_name():
    try:
        return st.secrets.get("OPENAI_MODEL", "gpt-4o-mini")
    except Exception:
        return os.environ.get("OPENAI_MODEL", "gpt-4o-mini")


api_key = get_key()
if not api_key:
    st.warning(
        "No OpenAI API key found. Add `OPENAI_API_KEY` to `.streamlit/secrets.toml` (local) or to the app's **Secrets** "
        "in Streamlit Community Cloud. The rest of the app works without it.", icon="🔑")
    sidebar_footer()
    st.stop()

from openai import OpenAI  # noqa: E402

bundle = load_bundle()
week = load_csv("week_predictions.csv")


@st.cache_data
def build_context():
    parts = [
        f"Selected model: {bundle['model_name']}. Trained from season {bundle['start_year']}. "
        f"Test seasons: {bundle['test_seasons']}. Features: {', '.join(bundle['features'])}.",
        "Walk-forward CV results:\n" + load_csv("cv_results.csv").to_string(index=False),
        "Training start-year experiment:\n" + load_csv("start_year_results.csv").to_string(index=False),
        "Test-set results (incl. betting market benchmark):\n" + load_csv("model_report.csv").drop(columns=["brier"], errors="ignore").to_string(index=False),
        "Permutation importance:\n" + load_csv("permutation_importance.csv").to_string(index=False),
        "Edge backtest ($100 bets when model beats market by min_edge):\n" + load_csv("backtest.csv").to_string(index=False),
        "Injury features test (same tuning with vs. without 4 injury-report features):\n"
        + load_csv("injury_comparison.csv").round(4).to_string(index=False),
        "Week-by-week replay accuracy, 2024 to now (share of games picked correctly):\n"
        + load_csv("past_predictions.csv").groupby(["season"])[["model_right", "odds_right"]].mean().round(3).to_string(),
        "This week's slate (probabilities are for the HOME team):\n" + week[
            ["away_team", "home_team", "model_prob", "market_prob", "edge", "pick", "why"]].round(3).to_string(index=False),
    ]
    return "\n\n".join(parts)


SYSTEM = (
    "You are the analyst inside Fourth Down, an educational NFL win-probability app. Users may have no ML background. "
    "Explain clearly and briefly, define jargon (log loss, calibration, regularization, walk-forward CV) in plain words, "
    "and ground every number in the context below. Never invent statistics, injuries, or news. If asked something the "
    "context can't answer, say so. Do not encourage gambling: when asked for bets, explain what the backtest shows "
    "(large model-market gaps lost money) and frame edges as prompts to investigate news.\n\nAPP RESULTS:\n"
)

if "chat" not in st.session_state:
    st.session_state.chat = []

examples = ["Why did you pick logistic regression over XGBoost?",
            "Explain log loss like I'm new to ML.",
            "Which game this week has the biggest disagreement with the market, and why might that be?",
            "Is the model well calibrated?"]
cols = st.columns(len(examples))
clicked = None
for c, q in zip(cols, examples):
    if c.button(q, width="stretch"):
        clicked = q

for m in st.session_state.chat:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

prompt = st.chat_input("Ask about the model or this week's games…") or clicked
if prompt:
    st.session_state.chat.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        client = OpenAI(api_key=api_key)
        msgs = [{"role": "system", "content": SYSTEM + build_context()}] + st.session_state.chat[-10:]
        try:
            stream = client.chat.completions.create(model=get_model_name(), messages=msgs, stream=True)
            answer = st.write_stream(c.choices[0].delta.content or "" for c in stream if c.choices)
        except Exception as e:  # show a readable error instead of crashing the page
            answer = f"⚠️ The AI request failed: {e}"
            st.error(answer)
    st.session_state.chat.append({"role": "assistant", "content": answer})

if st.session_state.chat and st.button("Clear conversation"):
    st.session_state.chat = []
    st.rerun()
sidebar_footer()
