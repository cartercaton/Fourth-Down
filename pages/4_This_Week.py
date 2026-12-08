import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from utils import american, contributions, load_bundle, load_csv, sidebar_footer

st.set_page_config(page_title="This Week · Fourth Down", page_icon="🗓️", layout="wide")
bundle = load_bundle()
week = load_csv("week_predictions.csv", parse_dates=["gameday"])

st.title(f"🗓️ This Week: {int(week.season.iloc[0])} Week {int(week.week.iloc[0])}")
st.markdown(
    "Model probability vs. market probability for every game on the slate. **Edge** = model minus market "
    "(home team's point of view). The Validation page showed that big edges usually mean the market knows something, "
    "so they're flagged for a closer look rather than recommended as bets."
)


def flag(edge):
    a = abs(edge)
    if a >= 0.10:
        return "🔎 Check the news", "Model and market disagree sharply. Look for injuries, QB changes, or other late news before trusting the model."
    if a >= 0.05:
        return "⚖️ Mild disagreement", "Worth a look. The model leans differently than the market."
    return "✅ Agree", "Model and market see this game about the same way."


st.sidebar.header("Filters")
sort_by = st.sidebar.radio("Sort games by", ["Kickoff", "Biggest disagreement", "Most confident pick"])
only_flags = st.sidebar.checkbox("Only show disagreements (≥ 5 pts)")

w = week.copy()
w["abs_edge"] = w.edge.abs()
w["conf"] = (w.model_prob - 0.5).abs()
if only_flags:
    w = w[w.abs_edge >= 0.05]
w = w.sort_values({"Kickoff": "gameday", "Biggest disagreement": "abs_edge", "Most confident pick": "conf"}[sort_by],
                  ascending=sort_by == "Kickoff")

c1, c2, c3 = st.columns(3)
c1.metric("Games", len(week))
c2.metric("Model & market agree (< 5 pts)", int((week.edge.abs() < 0.05).sum()))
c3.metric("Flagged to check news (≥ 10 pts)", int((week.edge.abs() >= 0.10).sum()))

cols = st.columns(2)
for i, (_, g) in enumerate(w.iterrows()):
    tag, tip = flag(g.edge)
    with cols[i % 2]:
        with st.container(border=True):
            st.markdown(f"**{g.away_team} @ {g.home_team}** · {g.gameday:%a %b %d} · {tag}")
            for src, prob in [("Model", g.model_prob), ("Market", g.market_prob)]:
                st.markdown(
                    f"""<div style="display:flex;align-items:center;gap:8px;margin:2px 0;font-size:0.85rem">
                    <span style="width:52px;opacity:.75">{src}</span>
                    <span style="width:36px;text-align:right">{g.away_team}</span>
                    <div style="flex:1;display:flex;height:16px;border-radius:4px;overflow:hidden">
                      <div style="width:{(1-prob)*100:.1f}%;background:#64748b"></div>
                      <div style="width:{prob*100:.1f}%;background:#a3e635"></div></div>
                    <span style="width:36px">{g.home_team}</span>
                    <span style="width:44px;text-align:right">{prob:.0%}</span></div>""",
                    unsafe_allow_html=True)
            st.markdown(
                f"Model: **{g.home_team} {g.model_prob:.0%}** · Market: **{g.home_team} {g.market_prob:.0%}** "
                f"(ML {american(g.home_moneyline)} / {american(g.away_moneyline)}) · Edge **{g.edge*100:+.1f} pts**")
            st.caption(f"Model pick: **{g.pick}**. Why: {g.why}. {tip}")

# ---------- Deep dive ----------
st.markdown("---")
st.markdown("### 🔍 Explain a prediction")
game = st.selectbox("Choose a game", week.game_id,
                    format_func=lambda gid: f"{week.set_index('game_id').loc[gid, 'away_team']} @ "
                                            f"{week.set_index('game_id').loc[gid, 'home_team']}")
row = week.set_index("game_id").loc[game]
contrib, intercept = contributions(bundle, row)
contrib = contrib.reindex(contrib.contribution.abs().sort_values(ascending=False).index).head(10)
contrib["direction"] = np.where(contrib.contribution > 0, f"Favors {row.home_team} (home)", f"Favors {row.away_team} (away)")
e1, e2 = st.columns([3, 2])
with e1:
    st.altair_chart(alt.Chart(contrib).mark_bar().encode(
        x=alt.X("contribution:Q", title="Push on the log-odds of a home win"),
        y=alt.Y("label:N", sort=alt.EncodingSortField("contribution", op="max", order="descending"), title=None),
        color=alt.Color("direction:N", legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["label", alt.Tooltip("contribution", format="+.3f")]), width="stretch")
with e2:
    p_expl = 1 / (1 + np.exp(-(intercept + contributions(bundle, row)[0].contribution.sum())))
    st.markdown(
        f"The explanation model starts from a baseline (league-average home edge) and adds each feature's push. "
        f"Bars to the right raise **{row.home_team}**'s chances; bars to the left raise **{row.away_team}**'s.\n\n"
        f"**Result:** {row.home_team} {p_expl:.0%} to win.")
    st.markdown("**Raw matchup values**")
    show = ["elo_diff", "diff_point_diff", "diff_off_epa", "diff_def_epa", "diff_off_success", "rest_diff",
            "home_qb_change", "away_qb_change"]
    st.dataframe(row[show].astype(float).round(3).rename("value").to_frame(), width="stretch")
st.caption("Probabilities are model estimates for education and analysis, not betting advice.")
sidebar_footer()
