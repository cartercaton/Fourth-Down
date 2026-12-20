import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from utils import load_csv, sidebar_footer

st.set_page_config(page_title="Week by Week · Fourth Down", page_icon="📅", layout="wide")
st.title("📅 Week by week: predicted vs. what happened")

past = load_csv("past_predictions.csv", parse_dates=["gameday"])
past = past[past.home_score.notna()].copy()
past["home_win"] = past.home_win.astype(int)
past["winner"] = np.where(past.home_win == 1, past.home_team, past.away_team)
past["model_pick"] = np.where(past.model_prob >= 0.5, past.home_team, past.away_team)
past["odds_pick"] = np.where(past.market_prob >= 0.5, past.home_team, past.away_team)
past["model_pct"] = np.maximum(past.model_prob, 1 - past.model_prob)
past["odds_pct"] = np.maximum(past.market_prob, 1 - past.market_prob)
past["gap_pts"] = ((past.model_prob - past.market_prob).abs() * 100).round().astype(int)
past["verdict"] = np.select([past.gap_pts >= 10, past.gap_pts >= 5], ["🔎 Check the news", "⚖️ Mild disagreement"], "✅ Agree")
past["model_right"] = past.model_right.astype(bool)
past["odds_right"] = past.odds_right.astype(bool)
PLAYOFF = {"WC": "Wild Card", "DIV": "Divisional", "CON": "Conference", "SB": "Super Bowl"}


def week_name(season, week):
    gt = past[(past.season == season) & (past.week == week)].game_type.iloc[0]
    return PLAYOFF.get(gt, f"Week {week}")


st.info("**Pick a season and week** to see every game: who **🤖 our model** picked, who the **💵 betting odds** favored, "
        "and **who actually won**. Each week is replayed with a model trained only on games played *before* that week, "
        "so nothing from the future leaks in.", icon="💡")

# ---------- selectors ----------
seasons = sorted(past.season.unique())
c1, c2 = st.columns([1, 3])
season = c1.radio("Season", seasons, index=len(seasons) - 1, horizontal=True)
weeks = sorted(past[past.season == season].week.unique())
# open on the latest week with a full slate (a week in progress may have only a few games so far)
counts = past[past.season == season].groupby("week").size()
default_week = next((w for w in reversed(weeks) if counts[w] >= 0.6 * counts.median()), weeks[-1])
week = c2.select_slider("Week", options=weeks, value=default_week, format_func=lambda w: week_name(season, w))
wk = past[(past.season == season) & (past.week == week)].sort_values("gameday")
n = len(wk)

# ---------- week summary ----------
st.markdown(f"### {season} {week_name(season, week)}")
mr, orr = int(wk.model_right.sum()), int(wk.odds_right.sum())
m1, m2, m3 = st.columns(3)
m1.metric("🤖 Model picks", f"{mr}–{n - mr}", f"{mr / n:.0%} right", delta_color="off")
m2.metric("💵 Betting odds picks", f"{orr}–{n - orr}", f"{orr / n:.0%} right", delta_color="off")
split = wk[wk.model_pick != wk.odds_pick]
m3.metric("Games where they disagreed", len(split),
          f"model won {int(split.model_right.sum())} of {len(split)}" if len(split) else "same pick every game",
          delta_color="off")
if len(split):
    st.markdown("**Where they disagreed:**\n" + "\n".join(
        f"- **{r.away_team} @ {r.home_team}** ({int(r.away_score)}–{int(r.home_score)}): model picked {r.model_pick} "
        f"({r.model_pct:.0%}), odds picked {r.odds_pick} ({r.odds_pct:.0%}). "
        f"**{r.winner} won, so {'our model' if r.model_right else 'the odds'} got it right.**"
        for _, r in split.iterrows()))

table = pd.DataFrame({
    "Game": wk.away_team + " @ " + wk.home_team,
    "Date": wk.gameday.dt.strftime("%a %b %d"),
    "Final": wk.away_score.astype(int).astype(str) + "–" + wk.home_score.astype(int).astype(str),
    "Winner": wk.winner,
    "🤖 Model pick": wk.model_pick + " (" + (wk.model_pct * 100).round().astype(int).astype(str) + "%)",
    "Model": wk.model_right.map({True: "✅", False: "❌"}),
    "💵 Odds pick": wk.odds_pick + " (" + (wk.odds_pct * 100).round().astype(int).astype(str) + "%)",
    "Odds": wk.odds_right.map({True: "✅", False: "❌"}),
    "Gap (pts)": wk.gap_pts,
    "Verdict at the time": wk.verdict,
})
st.dataframe(table, hide_index=True, width="stretch")

# ---------- season view ----------
st.markdown(f"### The {season} season, week by week")
sw = past[past.season == season].groupby("week").agg(
    games=("game_id", "size"), Model=("model_right", "mean"), Odds=("odds_right", "mean")).reset_index()
sw["label"] = [week_name(season, w) for w in sw.week]
long = sw.melt(id_vars=["week", "label", "games"], value_vars=["Model", "Odds"], var_name="Source", value_name="Accuracy")
long["Source"] = long.Source.map({"Model": "🤖 Our model", "Odds": "💵 Betting odds"})
a, b = st.columns([3, 1])
with a:
    lines = alt.Chart(long).mark_line(point=True).encode(
        x=alt.X("week:O", title="Week", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Accuracy:Q", title="Share of games picked right", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Source:N", scale=alt.Scale(domain=["🤖 Our model", "💵 Betting odds"], range=["#a3e635", "#60a5fa"]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["label", "Source", alt.Tooltip("Accuracy", format=".0%"), "games"])
    mark = alt.Chart(pd.DataFrame({"week": [week]})).mark_rule(strokeDash=[4, 4], color="gray").encode(x="week:O")
    half = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(color="#555").encode(y="y")
    st.altair_chart(half + lines + mark, width="stretch", height=300)
    st.caption("The dashed line marks the week you picked. Single weeks swing a lot (about 15 games each); "
               "the season totals are the fair comparison.")
with b:
    season_games = past[past.season == season]
    st.metric("🤖 Model, season", f"{season_games.model_right.mean():.1%}", f"{int(season_games.model_right.sum())} of {len(season_games)}",
              delta_color="off")
    st.metric("💵 Odds, season", f"{season_games.odds_right.mean():.1%}", f"{int(season_games.odds_right.sum())} of {len(season_games)}",
              delta_color="off")
    beat = int((sw.Model > sw.Odds).sum())
    st.caption(f"Our model beat the odds in **{beat}** of {len(sw)} weeks and tied in **{int((sw.Model == sw.Odds).sum())}**.")

with st.expander("How the replay works, and all seasons"):
    st.markdown(
        "- For each week, the model (the same tuned logistic regression the app uses) is retrained on every completed "
        "game **before** that week, then predicts that week's games.\n"
        "- It uses only pre-game information: team stats from earlier games, the Elo rating going in, and the final "
        "injury report.\n"
        "- Because it's retrained with today's feature set (including injuries), a week can differ slightly from what "
        "the app showed live. The **This Week** page's \"How we did last week\" box grades the picks the app actually published.")
    allsum = past.groupby("season").agg(Games=("game_id", "size"), Model=("model_right", "mean"), Odds=("odds_right", "mean"))
    st.dataframe(allsum.assign(Model=allsum.Model.map("{:.1%}".format), Odds=allsum.Odds.map("{:.1%}".format))
                 .rename(columns={"Model": "🤖 Model right", "Odds": "💵 Odds right"}), width="stretch")
sidebar_footer()
