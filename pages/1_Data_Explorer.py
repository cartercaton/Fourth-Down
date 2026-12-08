import altair as alt
import pandas as pd
import streamlit as st

from utils import DATA_DICTIONARY, FEATURE_GROUPS, load_bundle, load_games, sidebar_footer

st.set_page_config(page_title="Data Explorer · Fourth Down", page_icon="📊", layout="wide")
st.title("📊 Data Explorer")
st.markdown(
    "Before modeling, get to know the data. Each row is **one completed NFL game**. "
    "Every feature is computed **only from information available before kickoff**, so the model never sees the result it is predicting."
)

games = load_games()
bundle = load_bundle()
FEATURES = bundle["features"]

# ---------- Overview ----------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Games", f"{len(games):,}")
c2.metric("Seasons", f"{games.season.min()}–{games.season.max()}")
c3.metric("Home win rate", f"{games.home_win.mean():.1%}")
c4.metric("Games with betting lines", f"{games.market_prob.notna().mean():.0%}")

with st.expander("📖 Data sources & how features are built", expanded=False):
    st.markdown(
        """
- **Source:** [nflverse](https://github.com/nflverse/nflverse-data): official schedules, scores, closing betting lines, and play-by-play since 2006.
- **Team efficiency:** play-by-play is rolled up per team per game (EPA per play, success rate, turnovers), then averaged over each team's **previous** games with an exponentially weighted mean that favors recent games.
- **Elo:** a running strength rating updated after every game since 1999, adjusted for margin of victory and home field.
- **Matchup features:** each team stat enters as **home minus away**, so positive values favor the home team.
- **Market probability:** converted from closing moneylines with the bookmaker's margin removed. It is **not** used as a model input; it's the benchmark.
"""
    )
    dd = pd.DataFrame([{"Group": g, "Feature": f, "Meaning": DATA_DICTIONARY[f]}
                       for g, fs in FEATURE_GROUPS.items() for f in fs])
    st.dataframe(dd, hide_index=True, width="stretch")

# ---------- Browse ----------
st.markdown("### Browse the data")
seasons = sorted(games.season.unique())
f1, f2 = st.columns([1, 2])
season_pick = f1.multiselect("Season(s)", seasons, default=[seasons[-1]])
team_pick = f2.multiselect("Team(s)", sorted(set(games.home_team) | set(games.away_team)))
view = games[games.season.isin(season_pick)] if season_pick else games
if team_pick:
    view = view[view.home_team.isin(team_pick) | view.away_team.isin(team_pick)]
show_cols = ["gameday", "week", "away_team", "home_team", "away_score", "home_score",
             "market_prob", "elo_diff", "diff_off_epa", "diff_def_epa", "home_win"]
st.dataframe(view[show_cols].sort_values("gameday", ascending=False).round(3).assign(gameday=lambda d: d.gameday.dt.date),
             hide_index=True, width="stretch", height=280)
st.download_button("Download the full dataset (CSV)", games.to_csv(index=False),
                   "nfl_games_features.csv", "text/csv")

# ---------- Trends ----------
st.markdown("### What relates to winning?")
t1, t2 = st.columns(2)
with t1:
    hw = games.groupby("season", as_index=False)["home_win"].mean()
    chart = alt.Chart(hw).mark_line(point=True).encode(
        x=alt.X("season:O", title="Season"),
        y=alt.Y("home_win:Q", title="Home win rate", scale=alt.Scale(domain=[0.45, 0.62]),
                axis=alt.Axis(format="%")),
        tooltip=["season", alt.Tooltip("home_win", format=".1%")])
    rule = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(strokeDash=[4, 4], color="gray").encode(y="y")
    st.markdown("**Home-field advantage over time**")
    st.altair_chart(chart + rule, width="stretch")
    st.caption("Home teams have historically won about 56% of games, but the edge disappeared in 2020 "
               "(no fans) and has stayed smaller since. Models must learn this from recent data.")

with t2:
    corr = games[FEATURES + ["home_win"]].corr()["home_win"].drop("home_win").rename("corr").reset_index()
    corr.columns = ["feature", "corr"]
    st.markdown("**Correlation of each feature with a home win**")
    st.altair_chart(alt.Chart(corr).mark_bar().encode(
        x=alt.X("corr:Q", title="Correlation with home win"),
        y=alt.Y("feature:N", sort="-x", title=None),
        color=alt.condition("datum.corr > 0", alt.value("#2f7d4f"), alt.value("#b5443b")),
        tooltip=["feature", alt.Tooltip("corr", format=".3f")]), width="stretch")
    st.caption("Team strength and efficiency (Elo, point differential, offensive EPA) carry the most signal. "
               "Weather and venue features barely correlate on their own.")

# ---------- Feature deep dive ----------
st.markdown("### Feature deep dive")
feat = st.selectbox("Choose a feature", FEATURES, index=0,
                    format_func=lambda f: f"{f}: {DATA_DICTIONARY[f]}")
col = games[feat]
if col.nunique() <= 2:
    g = games.groupby(feat, as_index=False)["home_win"].agg(["mean", "count"]).reset_index()
    g.columns = [feat, "home_win_rate", "games"]
    g[feat] = g[feat].astype(str)
else:
    games_b = games.assign(bin=pd.qcut(col, 8, duplicates="drop"))
    g = games_b.groupby("bin", observed=True)["home_win"].agg(["mean", "count"]).reset_index()
    g.columns = [feat, "home_win_rate", "games"]
    g[feat] = g[feat].astype(str)
d1, d2 = st.columns([3, 2])
with d1:
    st.altair_chart(alt.Chart(g).mark_bar().encode(
        x=alt.X(f"{feat}:N", sort=None, title=f"{feat} (grouped into equal-size bins)"),
        y=alt.Y("home_win_rate:Q", title="Home win rate", axis=alt.Axis(format="%")),
        tooltip=[feat, alt.Tooltip("home_win_rate", format=".1%"), "games"]), width="stretch")
with d2:
    st.markdown("**Summary statistics**")
    st.dataframe(col.describe().to_frame().T.round(3), width="stretch")
    trend = g["home_win_rate"].iloc[-1] - g["home_win_rate"].iloc[0]
    st.markdown(
        f"Moving from the lowest to the highest group changes the home win rate by **{trend:+.1%}**. "
        + ("That's a strong, steady relationship, so this feature should be useful." if abs(trend) > 0.25 else
           "That's a modest relationship. The feature may help only in combination with others." if abs(trend) > 0.08 else
           "That's a weak relationship, so expect the model to rely on this feature very little.")
    )
sidebar_footer()
