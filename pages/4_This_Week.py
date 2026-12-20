import altair as alt
import pandas as pd
import streamlit as st

from datetime import datetime
from zoneinfo import ZoneInfo

from live_injuries import apply_live, fetch_sleeper_players, is_out
from utils import american, contributions, load_bundle, load_csv, sidebar_footer

st.set_page_config(page_title="This Week · Fourth Down", page_icon="🗓️", layout="wide")
bundle = load_bundle()
week = load_csv("week_predictions.csv", parse_dates=["gameday"])


# ---------------------------------------------------------------- live injuries (Sleeper)
@st.cache_data(show_spinner=False)
def sleeper_players(day):
    """Cached per calendar day: Sleeper asks that the player list be pulled at most once a day."""
    return fetch_sleeper_players()


starters = None
try:
    starters = load_csv("week_starters.csv")
except FileNotFoundError:
    pass
st.sidebar.header("Injuries")
use_live = st.sidebar.toggle("Live injury updates (Sleeper)", value=starters is not None,
                             disabled=starters is None,
                             help="Checks every starter's current status on Sleeper once a day and re-scores the games. "
                                  "Off = the official Friday injury report the model was built from.")
live_info, inj_status = None, None
if use_live and starters is not None:
    try:
        with st.spinner("Checking live injury statuses…"):
            players = sleeper_players(datetime.now(ZoneInfo("America/Chicago")).strftime("%Y-%m-%d"))
            week, inj_status, live_info = apply_live(week, starters, players, bundle["model"], bundle["features"])
    except Exception as e:  # Sleeper down or changed: fall back to the saved predictions
        live_info = {"error": str(e)[:120]}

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
    "diff_off_starters_out": "{t} has fewer offensive starters injured",
    "diff_def_starters_out": "{t} has fewer defensive starters injured",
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
    # Injured starting QBs (from the official injury report)
    if g.get("home_qb_out", 0) == 1:
        items.append((c["home_qb_out"] * sign, f"{home}'s starting QB is listed out"))
    if g.get("away_qb_out", 0) == 1:
        items.append((c["away_qb_out"] * sign, f"{away}'s starting QB is listed out"))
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


def injury_shift(g):
    """How much live injury news moved this game, in plain words (empty if nothing changed)."""
    if "model_prob_published" not in g or pd.isna(g.model_prob_published):
        return ""
    d = (g.model_prob - g.model_prob_published) * 100
    if abs(d) < 0.5:
        return ""
    return f"{g.home_team if d > 0 else g.away_team} +{abs(d):.0f} pts"


def injury_lines(g):
    """Starters with a live status for this game, most serious first, as markdown bullets."""
    if inj_status is None:
        return []
    order = {"Out": 0, "Doubtful": 1, "Questionable": 2, "IR": 3, "PUP": 3, "Sus": 3}
    s = inj_status[(inj_status.game_id == g.game_id) & inj_status.status.isin(order)].copy()
    s["rank"] = s.status.map(order)
    s["counted"] = is_out(s)
    lines = []
    for _, r in s.sort_values(["rank", "team"]).iterrows():
        tag = "**" + r.status + "**" if r.counted else r.status
        note = " (counted)" if r.counted else ""
        qb = " · starting QB" if r.is_qb else ""
        lines.append(f"{r.team} {r.player_name} ({r.pos}{qb}): {tag}{note}")
    return lines


# ---------------------------------------------------------------- page
st.title(f"🗓️ This Week: {int(week.season.iloc[0])} Week {int(week.week.iloc[0])}")
if live_info and "error" not in live_info:
    st.success(f"🩺 **Live injuries from Sleeper** (as of {live_info['as_of']}): **{live_info['counted_out']}** starters "
               f"listed Out or Doubtful across this week's games. **{live_info['changed_games']}** game"
               f"{'s' if live_info['changed_games'] != 1 else ''} changed from the published predictions.")
elif live_info:
    st.warning("Live injury update unavailable right now, so these predictions use the official Friday injury report.",
               icon="🩺")

st.info("**How to read it:** for each game, see who **🤖 our model** picks and who the **💵 betting odds** favor. "
        "**✅ Agree** = trust it. **🔎 Check the news** = they disagree a lot, so the odds probably know something "
        "(like an injury) that the model doesn't.", icon="💡")
with st.expander("📘 More on reading this page"):
    st.markdown(
        """
- **Win %** is each team's chance of winning. Bars show the **away team on the left (gray)** and the **home team on the right (green)**.
- **Betting odds** are converted to win % with the sportsbook's built-in cut removed.
- **Gap** = how far apart the model and odds are, in percentage points: under 5 = ✅ agree, 5–10 = ⚖️ mild disagreement, 10+ = 🔎 check the news.
- In our 2024–26 backtest, betting on big gaps **lost money**, which is why the app doesn't call them picks.
- **Injuries:** the model reads the official injury report (players listed Out or Doubtful). It can't see Sunday-morning scratches, so a big gap can still mean late news.
- **Confidence:** 50–55% *toss-up*, 55–65% *slight favorite*, 65–75% *solid favorite*, 75%+ *heavy favorite*.
"""
    )

# ---------- last week's scorecard ----------
try:
    lw = load_csv("last_week_results.csv")
    hist = load_csv("results_history.csv")
except FileNotFoundError:
    lw = None
if lw is not None and len(lw):
    n = len(lw)
    mr, orr = int(lw.model_right.sum()), int(lw.odds_right.sum())
    st.markdown(f"### 📋 How we did last week (Week {int(lw.week.iloc[0])})")
    s1, s2, s3 = st.columns(3)
    s1.metric("🤖 Model picks", f"{mr}–{n - mr}", f"{mr / n:.0%} right", delta_color="off")
    s2.metric("💵 Betting odds picks", f"{orr}–{n - orr}", f"{orr / n:.0%} right", delta_color="off")
    flagged = lw[lw.verdict == "Check the news"]
    if len(flagged):
        f_odds = int(flagged.odds_right.sum())
        s3.metric("🔎 Flagged games: odds were right", f"{f_odds} of {len(flagged)}",
                  "flag worked" if f_odds == len(flagged) else "mixed", delta_color="off")
    split = lw[lw.model_pick != lw.odds_pick]
    lines = []
    for _, r in split.iterrows():
        who = "the odds" if r.odds_right else "our model"
        lines.append(f"**{r.away_team} @ {r.home_team}** ({int(r.away_score)}–{int(r.home_score)}): model picked {r.model_pick}, "
                     f"odds picked {r.odds_pick}. **{r.winner} won, so {who} got it right.**"
                     + (" This was a 🔎 *check the news* game." if r.verdict == "Check the news" else ""))
    if lines:
        st.markdown("The model and odds only picked differently in "
                    f"**{len(split)} game{'s' if len(split) != 1 else ''}**:\n\n" + "\n".join(f"- {x}" for x in lines))
    else:
        st.markdown("The model and odds picked the same winner in every game.")
    with st.expander("Every game from last week"):
        tbl = pd.DataFrame({
            "Game": lw.away_team + " @ " + lw.home_team,
            "Final": lw.away_score.astype(int).astype(str) + "–" + lw.home_score.astype(int).astype(str),
            "Winner": lw.winner,
            "🤖 Model pick": lw.model_pick + " (" + (lw.model_pct * 100).round().astype(int).astype(str) + "%)",
            "Model": lw.model_right.map({True: "✅", False: "❌"}),
            "💵 Odds pick": lw.odds_pick + " (" + (lw.odds_pct * 100).round().astype(int).astype(str) + "%)",
            "Odds": lw.odds_right.map({True: "✅", False: "❌"}),
            "Verdict at the time": lw.verdict,
        })
        st.dataframe(tbl, hide_index=True, width="stretch")
        if len(hist) > 1:
            st.caption(f"Season tracker: model {int(hist.model_correct.sum())}/{int(hist.games.sum())}, "
                       f"odds {int(hist.odds_correct.sum())}/{int(hist.games.sum())} across {len(hist)} graded weeks.")
    st.markdown("---")

# ---------- at a glance ----------
st.markdown("### This week's games")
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
        **({"🩺 Injury update": injury_shift(g) or "—"} if live_info and "error" not in live_info else {}),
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
    inj_lines, shift = injury_lines(g), injury_shift(g)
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
            if shift:
                st.caption(f"🩺 Live injury news moved this game: {shift} since the published prediction "
                           f"({g.home_team} {g.model_prob_published:.0%} → {g.model_prob:.0%}).")
            if inj_lines:
                with st.expander(f"🩺 Injury report: {len(inj_lines)} starter{'s' if len(inj_lines) != 1 else ''} listed"):
                    st.markdown("\n".join(f"- {x}" for x in inj_lines))
                    st.caption("Out and Doubtful count in the model, the same rule it was trained on (plus anyone "
                               "moved to IR after this week's report ruled him out). Players already on IR are "
                               "reflected in recent team form.")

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
    elif f in ("home_qb_out", "away_qb_out"):
        t = g.home_team if f.startswith("home") else g.away_team
        label = f"{t} starting QB {'is listed out' if g[f] == 1 else 'is healthy'}"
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
    tooltip=["Factor", "Helps"]), width="stretch", height=320)
pick = g.home_team if g.model_prob >= 0.5 else g.away_team
st.markdown(f"**Bottom line:** adding up all the factors, the model gives **{pick} a "
            f"{max(g.model_prob, 1 - g.model_prob):.0%} chance** ({confidence_word(g.model_prob)}). "
            f"The market gives {g.home_team} {g.market_prob:.0%} and {g.away_team} {1 - g.market_prob:.0%}.")
st.caption("Probabilities are model estimates for education and analysis, not betting advice.")
sidebar_footer()
