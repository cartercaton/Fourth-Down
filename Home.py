import streamlit as st

from utils import load_bundle, load_csv, load_games, sidebar_footer

st.set_page_config(page_title="Fourth Down · NFL Model vs. Market", page_icon="🏈", layout="wide")

games = load_games()
bundle = load_bundle()
report = load_csv("model_report.csv")
week = load_csv("week_predictions.csv")

st.title("🏈 Fourth Down")
st.subheader("An ML toolbox for NFL win probability, built to compare a transparent model against the betting market")

st.markdown(
    """
Fourth Down walks you through the **complete predictive-modeling workflow** on real NFL data.
You don't need an ML background to use it: every step explains what it does and why it matters.
"""
)

m_row = report.set_index("model")
best = bundle["model_name"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Games in dataset", f"{len(games):,}", f"{games.season.min()}–{games.season.max()}")
c2.metric("Model features", len(bundle["features"]))
c3.metric(f"Test accuracy ({best})", f"{m_row.loc[best, 'accuracy']:.1%}",
          f"{m_row.loc[best, 'accuracy'] - m_row.loc['Home-team prior', 'accuracy']:+.1%} vs. always picking home",
          delta_color="normal")
c4.metric("Test accuracy (betting market)", f"{m_row.loc['Betting market (closing)', 'accuracy']:.1%}")

st.markdown("### The workflow")
steps = [
    ("1 · Data Explorer", "pages/1_Data_Explorer.py",
     "See the data: 20 seasons of games, betting lines, and team efficiency built from about 1M plays. Explore which factors relate to winning."),
    ("2 · Model Lab", "pages/2_Model_Lab.py",
     "Pick a model (logistic regression, random forest, XGBoost), set its hyperparameters, choose features, and test it with walk-forward cross-validation."),
    ("3 · Validation", "pages/3_Validation.py",
     "See how the tuned models perform on seasons they never saw: accuracy, log loss, calibration, feature importance, and a betting backtest."),
    ("4 · This Week", "pages/4_This_Week.py",
     "This week's games: model probability vs. market probability, with a plain-English explanation of every prediction."),
    ("5 · AI Analyst", "pages/5_AI_Analyst.py",
     "Ask questions about the model, the metrics, or a matchup and get answers grounded in the app's results."),
]
cols = st.columns(len(steps))
for col, (title, page, desc) in zip(cols, steps):
    with col:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(desc)
            st.page_link(page, label="Open →")

st.markdown("### Key findings")
st.markdown(
    f"""
- **Tuned, regularized {best.lower()}** won walk-forward cross-validation. More complex models (random forest, XGBoost) did not generalize better: NFL outcomes are noisy, so simple models win.
- On unseen seasons ({', '.join(map(str, bundle['test_seasons']))}), the model beats the naive and Elo baselines and is **well calibrated**.
- **The betting market is still sharper** because it reflects injuries and news the model can't see. Big model–market disagreements tend to mean *the market knows something*, so the app flags them as **"check the news"**, not as bets.
"""
)
st.info("Fourth Down is an educational analysis tool, not betting advice.", icon="ℹ️")
sidebar_footer()
