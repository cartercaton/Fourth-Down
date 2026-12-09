import altair as alt
import pandas as pd
import streamlit as st

from utils import american, contributions, load_bundle, load_csv, sidebar_footer

st.set_page_config(page_title="This Week · Fourth Down", page_icon="🗓️", layout="wide")
bundle = load_bundle()
week = load_csv("week_predictions.csv", parse_dates=["gameday"])

# ---------------------------------------------------------------- plain-English helpers
# How each feature reads when it favors a team ({t} = that team)
PHRASES = {
    "elo_diff": "{t} is the stronger team overall (Elo rating)",
    "diff_point_diff": "{t} has been outscoring opponents by more lately",
    "diff_off_epa": "{t}'s offense has been more efficient play-for-play",
    "diff_def_epa": "{t}'s defense has been tougher to move the ball against",
    "diff_off_pass_epa": "{t} has the more effective passing game",
    "diff_off_rush_epa": "{t} has the more effective running game",
    "diff_off_success": "{t}'s offense keeps drives on schedule more often",
    "diff_def_success": "{t}'s defense wins more individual plays",
    "diff_to_margin": "{t} has been winning the turnover battle",
    "rest_diff": "{t} has extra days of rest",
}


def confidence_word(p):
    p = max(p, 1 - p)
    if p < 0.55:
        return "toss-up"
    if p < 0.65:
        return "slight favorite"
    if p < 0.75:
        return "solid favorite"
    return "heavy favorite"


def explain_game(g):
    """Return (reasons_for_pick, reasons_against_pick) as plain sentences."""
    contrib, home_edge = contributions(bundle, g)
    c = contrib.set_index("feature")["contribution"]
    home, away = g.home_team, g.away_team
    pick_home = g.model_prob >= 0.5
    pick, other = (home, away) if pick_home else (away, home)
    sign = 1 if pick_home else -1

    items = []  # (strength toward pick, sentence)
    for f, text in PHRASES.items():
        v = c[f] * sign
        items.append((v, text.format(t=pick if v > 0 else other)))
    # QB changes only matter when one actually happened
    if g.home_qb_change == 1:
        items.append((c["home_qb_change"] * sign, f"{home} is starting a different QB than last game"))
    if g.away_qb_change == 1:
        items.append((c["away_qb_change"] * sign, f"{away} is starting a different QB than last game"))
    # The model's built-in home-field edge
    if g.neutral == 0:
        items.append((home_edge * sign, f"{home} is playing at home"))

    pro = [t for v, t in sorted(items, key=lambda x: -x[0]) if v > 0.03][:3]
    con = [t for v, t in sorted(items, key=lambda x: x[0]) if v < -0.03][:2]
    return pro, con


def gap_pts(g):
    """Model-vs-market gap in whole percentage points (the number shown on the page)."""
    return round(abs(g.model_prob - g.market_prob) * 100)


def verdict(g):
    gap = gap_pts(g) / 100
    model_pick = g.home_team if g.model_prob >= 0.5 else g.away_team
    market_fav = g.home_team if g.market_prob >= 0.5 else g.away_team
    same = model_pick == market_fav
    if gap >= 0.10:
        return ("🔎", "Check the news",
                ("The model and market pick different winners and are far apart." if not same else
                 f"Both like {model_pick}, but the model is much more confident than the market.")
                + " When the gap is this big, the market usually knows something the model can't see "
                  "(an injury, a benching, resting starters). Look into it before trusting the model.", "#f59e0b")
    if gap >= 0.05:
        return ("⚖️", "Mild disagreement",
                ("They lean toward different teams in a close game." if not same else
                 f"Both pick {model_pick}; they differ a bit on how likely it is."), "#60a5fa")
    return ("✅", "Model and market agree",
            ("Both see a coin-flip game." if not same else
             f"Both pick {model_pick} with about the same confidence."), "#22c55e")


def prob_bar(label, away, home, p_home):
    p_away = 1 - p_home
    return f"""
<div style="display:flex;align-items:center;gap:10px;margin:4px 0;font-size:0.9rem">
  <span style="width:78px;opacity:.8">{label}</span>
  <span style="width:70px;text-align:right"><b>{away}</b> {p_away:.0%}</span>
  <div style="flex:1;display:flex;height:18px;border-radius:5px;overflow:hidden;border:1px solid #444">
    <div style="width:{p_away*100:.1f}%;background:#64748b"></div>
    <div style="width:{p_home*100:.1f}%;background:#a3e635"></div>
  </div>
  <span style="width:70px">{p_home:.0%} <b>{home}</b></span>
</div>"""


# ---------------------------------------------------------------- page
st.title(f"🗓️ This Week: {int(week.season.iloc[0])} Week {int(week.week.iloc[0])}")
st.markdown("For every game: **who the model picks**, **who the betting market favors**, whether they agree, "
            "and **why** the model leans the way it does.")

with st.expander("📘 How to read this page", expanded=True):
    st.markdown(
        """
- **Win %** is each team's chance of winning. The bars always show the **away team on the left (gray)** and the **home team on the right (green)**.
- **🤖 Model** is our machine-learning model, which uses team strength, efficiency, rest, and QB changes.
- **💵 Market** is what the betting odds imply, with the sportsbook's built-in cut removed. It reflects injury news and expert money, so it's a tough benchmark.
- **Gap** is how far apart the model and market are, in percentage points.
  - ✅ **Under 5 points:** they agree.
  - ⚖️ **5–10 points:** mild disagreement.
  - 🔎 **10+ points:** check the news. In our 2024–26 backtest, betting on these big gaps **lost money**, because the market usually had information the model didn't.
- **Confidence:** 50–55% is a *toss-up*, 55–65% a *slight favorite*, 65–75% a *solid favorite*, and 75%+ a *heavy favorite*.
"""
    )

# ---------- at a glance ----------
rows = []
for _, g in week.iterrows():
    mp = g.home_team if g.model_prob >= 0.5 else g.away_team
    mf = g.home_team if g.market_prob >= 0.5 else g.away_team
    icon, title, _, _ = verdict(g)
    gap = gap_pts(g) / 100
    rows.append({
        "Game": f"{g.away_team} @ {g.home_team}",
        "Kickoff": f"{g.gameday:%a %b %d}",
        "🤖 Model pick": f"{mp} ({max(g.model_prob, 1 - g.model_prob):.0%})",
        "💵 Market favorite": f"{mf} ({max(g.market_prob, 1 - g.market_prob):.0%})",
        "Gap (pts)": gap_pts(g),
        "Verdict": f"{icon} {title}",
        "_gap": gap, "_date": g.gameday, "_conf": abs(g.model_prob - 0.5), "_id": g.game_id,
    })
glance = pd.DataFrame(rows)

c1, c2, c3 = st.columns(3)
c1.metric("✅ Model & market agree", int((glance._gap < 0.05).sum()), help="Gap under 5 points")
c2.metric("⚖️ Mild disagreement", int(((glance._gap >= 0.05) & (glance._gap < 0.10)).sum()), help="Gap of 5–10 points")
c3.metric("🔎 Check the news", int((glance._gap >= 0.10).sum()), help="Gap of 10+ points")

st.markdown("### This week at a glance")
sort_by = st.radio("Sort by", ["Kickoff", "Biggest gap", "Most confident model pick"], horizontal=True)
key = {"Kickoff": "_date", "Biggest gap": "_gap", "Most confident model pick": "_conf"}[sort_by]
glance = glance.sort_values(key, ascending=(sort_by == "Kickoff"))
st.dataframe(glance[[c for c in glance.columns if not c.startswith("_")]], hide_index=True, width="stretch")

# ---------- game cards ----------
st.markdown("### Game by game")
only_flags = st.checkbox("Only show games where the model and market disagree (gap ≥ 5 pts)")
order = glance[glance._gap >= 0.05]._id if only_flags else glance._id
w = week.set_index("game_id").loc[list(order)].reset_index()

cols = st.columns(2)
for i, (_, g) in enumerate(w.iterrows()):
    icon, title, detail, color = verdict(g)
    pick = g.home_team if g.model_prob >= 0.5 else g.away_team
    fav = g.home_team if g.market_prob >= 0.5 else g.away_team
    pro, con = explain_game(g)
    kickoff = pd.to_datetime(g.gametime, format="%H:%M")
    with cols[i % 2]:
        with st.container(border=True):
            st.markdown(f"#### {g.away_team} @ {g.home_team}")
            st.caption(f"{g.gameday:%A, %b %d} · {kickoff.strftime('%I:%M %p').lstrip('0')} ET")
            st.markdown(
                f"<div style='border-left:4px solid {color};padding:6px 10px;margin:4px 0 10px 0;"
                f"background:rgba(255,255,255,0.03);border-radius:4px'><b>{icon} {title}</b><br>"
                f"<span style='font-size:0.88rem;opacity:.9'>{detail}</span></div>",
                unsafe_allow_html=True)
            a, b = st.columns(2)
            a.markdown(f"**🤖 Model:** {pick} wins  \n**{max(g.model_prob, 1 - g.model_prob):.0%}** · {confidence_word(g.model_prob)}")
            b.markdown(f"**💵 Market:** {fav} favored  \n**{max(g.market_prob, 1 - g.market_prob):.0%}** · {confidence_word(g.market_prob)}")
            st.markdown(prob_bar("🤖 Model", g.away_team, g.home_team, g.model_prob) +
                        prob_bar("💵 Market", g.away_team, g.home_team, g.market_prob), unsafe_allow_html=True)
            st.caption(f"Betting line: {g.away_team} {american(g.away_moneyline)} / {g.home_team} {american(g.home_moneyline)} "
                       f"· Gap: {gap_pts(g)} pts")
            if pro:
                st.markdown(f"**Why the model likes {pick}:**\n" + "\n".join(f"- {r}" for r in pro))
            else:
                st.markdown(f"**Why the model likes {pick}:** no single factor stands out. It's close to a coin flip.")
            if con:
                st.markdown(f"**Working against {pick}:**\n" + "\n".join(f"- {r}" for r in con))

# ---------- deep dive ----------
st.markdown("---")
st.markdown("### 🔍 Break down one game")
st.markdown("See every factor the model weighed. **Longer bars matter more.** Each bar points toward the team it helps.")
game = st.selectbox("Choose a game", week.game_id,
                    format_func=lambda gid: f"{week.set_index('game_id').loc[gid, 'away_team']} @ "
                                            f"{week.set_index('game_id').loc[gid, 'home_team']}")
g = week.set_index("game_id").loc[game]
contrib, _ = contributions(bundle, g)
named = []
for _, r in contrib.iterrows():
    f, v = r.feature, r.contribution
    team = g.home_team if v > 0 else g.away_team
    if f in PHRASES:
        label = PHRASES[f].format(t=team)
    elif f in ("home_qb_change", "away_qb_change"):
        t = g.home_team if f.startswith("home") else g.away_team
        label = f"{t} {'has a new starting QB' if g[f] == 1 else 'has its usual starting QB'}"
    else:
        label = r.label
    named.append({"Factor": label, "Push": v, "Helps": team})
dd = pd.DataFrame(named)
dd = dd.reindex(dd.Push.abs().sort_values(ascending=False).index).head(8)
st.altair_chart(alt.Chart(dd).mark_bar().encode(
    x=alt.X("Push:Q", title=f"← helps {g.away_team}          helps {g.home_team} →",
            axis=alt.Axis(labels=False, ticks=False)),
    y=alt.Y("Factor:N", sort=alt.EncodingSortField("Push", op="max", order="descending"), title=None,
            axis=alt.Axis(labelLimit=420)),
    color=alt.Color("Helps:N", scale=alt.Scale(domain=[g.away_team, g.home_team], range=["#64748b", "#a3e635"]),
                    legend=alt.Legend(orient="bottom", title="Helps")),
    tooltip=["Factor", "Helps"]).properties(height=320), width="stretch")
pick = g.home_team if g.model_prob >= 0.5 else g.away_team
st.markdown(f"**Bottom line:** adding up all the factors, the model gives **{pick} a "
            f"{max(g.model_prob, 1 - g.model_prob):.0%} chance** ({confidence_word(g.model_prob)}). "
            f"The market gives {g.home_team} {g.market_prob:.0%} and {g.away_team} {1 - g.market_prob:.0%}.")
st.caption("Probabilities are model estimates for education and analysis, not betting advice.")
sidebar_footer()
