import streamlit as st

from utils import load_bundle, load_csv, load_games, sidebar_footer

st.set_page_config(page_title="Fourth Down · NFL Model vs. Market", page_icon="🏈", layout="wide")

games = load_games()
bundle = load_bundle()
m = load_csv("model_report.csv").set_index("model")
BEST = bundle["model_name"]

st.title("🏈 Fourth Down")
st.markdown("#### Predict NFL games with machine learning, and see how the model compares to the betting odds.")
st.markdown("Built for fans and analysts who don't know ML. Every page explains what it shows in plain English.")

c1, c2, c3 = st.columns(3)
c1.metric("NFL games analyzed", f"{len(games):,}", f"{games.season.min()} to {games.season.max()}", delta_color="off")
c2.metric("Our model picks the winner", f"{m.loc[BEST, 'accuracy']:.0%}", "on seasons it never saw", delta_color="off")
c3.metric("Betting odds pick the winner", f"{m.loc['Betting market (closing)', 'accuracy']:.0%}", "the toughest benchmark",
          delta_color="off")

st.markdown("### How it works")
steps = [
    ("1 · Explore the data", "pages/1_Data_Explorer.py", "What wins NFL games?"),
    ("2 · Build a model", "pages/2_Model_Lab.py", "Pick a model, tune it, test it."),
    ("3 · Check the results", "pages/3_Validation.py", "How good is it, really?"),
    ("4 · This week's games", "pages/4_This_Week.py", "Model vs. betting odds."),
    ("5 · Week by week", "pages/5_Week_by_Week.py", "Predicted vs. what happened."),
    ("6 · Ask the AI", "pages/6_AI_Analyst.py", "Questions in plain English."),
]
for col, (title, page, desc) in zip(st.columns(len(steps)), steps):
    with col:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(desc)
            st.page_link(page, label="Open →")

st.markdown("### What we found")
st.markdown(
    """
1. **Team strength and recent offense matter most.** Weather and venue barely matter.
2. **Injury reports help.** Adding who's out (especially the starting QB) raised accuracy from 65.3% to 66.8%.
3. **A simple model works best.** Complex models didn't predict any better, so we picked the easiest one to explain.
4. **The betting odds are still better than our model,** because they also see late scratches and news. When the two disagree a lot, the app says **"check the news,"** not "bet."
"""
)
st.caption("Fourth Down is an educational analysis tool, not betting advice.")
sidebar_footer()
