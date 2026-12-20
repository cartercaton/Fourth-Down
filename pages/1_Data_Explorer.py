import altair as alt
import pandas as pd
import streamlit as st

from utils import DATA_DICTIONARY, FEATURE_GROUPS, load_bundle, load_games, sidebar_footer

st.set_page_config(page_title="Data Explorer · Fourth Down", page_icon="📊", layout="wide")
st.title("📊 Explore the data")

games = load_games()
bundle = load_bundle()
FEATURES = bundle["features"]
LABELS = bundle["labels"]

st.info(
    f"**The takeaway:** we have **{len(games):,} real NFL games** ({games.season.min()}–{games.season.max()}). "
    "**Team strength and recent offense** relate most to winning. Weather and venue barely matter. "
    "Every stat uses only what was known **before kickoff**.", icon="💡")

c1, c2, c3 = st.columns(3)
c1.metric("Games", f"{len(games):,}")
c2.metric("Stats per game", len(FEATURES))
c3.metric("Home team wins", f"{games.home_win.mean():.0%}")

# ---------- Chart 1: what relates to winning ----------
st.markdown("### Which stats relate to winning?")
corr = games[FEATURES + ["home_win"]].corr()["home_win"].drop("home_win")
corr = corr.reindex(corr.abs().sort_values(ascending=False).index).head(8).rename("corr").reset_index()
corr.columns = ["feature", "corr"]
corr["label"] = corr.feature.map(lambda f: LABELS.get(f, f))
corr["Direction"] = corr["corr"].map(lambda v: "Helps the home team" if v > 0 else "Hurts the home team")
a, b = st.columns([3, 2])
with a:
    st.altair_chart(alt.Chart(corr).mark_bar().encode(
        x=alt.X("corr:Q", title="How strongly it relates to a home win"),
        y=alt.Y("label:N", sort=alt.EncodingSortField("corr", op="max", order="descending"), title=None,
                axis=alt.Axis(labelLimit=300, labelOverlap=False)),
        color=alt.Color("Direction:N", scale=alt.Scale(domain=["Helps the home team", "Hurts the home team"],
                                                       range=["#a3e635", "#f87171"]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["label", alt.Tooltip("corr", format=".2f")]), width="stretch", height=300)
with b:
    st.markdown(
        "Each bar shows how closely a stat moves with the home team winning. **Longer bars = stronger link.**\n\n"
        "- **Overall team strength** (Elo rating) leads.\n"
        "- **Recent scoring margin and offensive efficiency** come next.\n"
        "- Red bars hurt the home team: for example, a defense that has been giving up more per play.")

# ---------- Chart 2: home field ----------
st.markdown("### Home-field advantage is shrinking")
hw = games.groupby("season", as_index=False)["home_win"].mean()
a, b = st.columns([3, 2])
with a:
    line = alt.Chart(hw).mark_line(point=True).encode(
        x=alt.X("season:O", title="Season"),
        y=alt.Y("home_win:Q", title="Home team win rate", scale=alt.Scale(domain=[0.45, 0.62]), axis=alt.Axis(format="%")),
        tooltip=["season", alt.Tooltip("home_win", format=".0%")])
    rule = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(strokeDash=[4, 4], color="gray").encode(y="y")
    st.altair_chart((line + rule), width="stretch", height=260)
with b:
    st.markdown("Home teams won about **57%** of games before 2020. In **2020, with no fans,** it fell to **50%**, "
                "and it has averaged about **54%** since. The model learns this from the data.")

# ---------- Details ----------
st.markdown("### Details")
with st.expander("📖 Where the data comes from and how stats are built"):
    st.markdown(
        """
- **Source:** [nflverse](https://github.com/nflverse/nflverse-data): official scores, betting odds, and about 1 million plays since 2006.
- **Team stats** are averages of each team's **previous** games, weighted toward recent games, so a game never sees its own result.
- **Elo rating** is an overall team-strength score that we calculate from every result since 1999.
- **Matchup stats** are **home minus away**, so a positive number favors the home team.
- **Injuries** come from the official NFL injury reports and depth charts (2009 onward). A *starter* is anyone listed first-string in the 3 weeks before the game; he counts as *out* if the final report lists him Out or Doubtful. On the This Week page, these statuses are refreshed daily from the Sleeper API.
- **Betting odds** are *not* a model input. We only use them to compare against.
"""
    )
    dd = pd.DataFrame([{"Group": g, "Stat": LABELS.get(f, f), "Meaning": DATA_DICTIONARY[f]}
                       for g, fs in FEATURE_GROUPS.items() for f in fs])
    st.dataframe(dd, hide_index=True, width="stretch")

with st.expander("🔎 Look up any game"):
    seasons = sorted(games.season.unique())
    f1, f2 = st.columns([1, 2])
    season_pick = f1.multiselect("Season(s)", seasons, default=[seasons[-1]])
    team_pick = f2.multiselect("Team(s)", sorted(set(games.home_team) | set(games.away_team)))
    view = games[games.season.isin(season_pick)] if season_pick else games
    if team_pick:
        view = view[view.home_team.isin(team_pick) | view.away_team.isin(team_pick)]
    show = view[["gameday", "week", "away_team", "home_team", "away_score", "home_score", "market_prob", "elo_diff"]] \
        .sort_values("gameday", ascending=False).assign(gameday=lambda d: d.gameday.dt.date)
    st.dataframe(show.round(2).rename(columns={"market_prob": "Home win % (odds)", "elo_diff": "Elo edge (home)"}),
                 hide_index=True, width="stretch", height=280)
    st.download_button("Download the full dataset (CSV)", games.to_csv(index=False), "nfl_games_features.csv", "text/csv")

with st.expander("📈 Dig into one stat"):
    feat = st.selectbox("Choose a stat", FEATURES, format_func=lambda f: LABELS.get(f, f))
    col = games[feat]
    if col.nunique() <= 2:
        g = games.groupby(feat, as_index=False)["home_win"].mean()
        g[feat] = g[feat].map({0: "No", 1: "Yes"})
        x_title = LABELS.get(feat, feat)
    else:
        g = games.assign(bin=pd.qcut(col, 6, duplicates="drop")).groupby("bin", observed=True, as_index=False)["home_win"].mean()
        g[feat] = [f"Group {i + 1}" for i in range(len(g))]
        x_title = f"{LABELS.get(feat, feat)}, split into equal groups from low to high"
    st.altair_chart(alt.Chart(g).mark_bar().encode(
        x=alt.X(f"{feat}:N", sort=None, title=x_title),
        y=alt.Y("home_win:Q", title="Home team win rate", axis=alt.Axis(format="%")),
        tooltip=[alt.Tooltip("home_win", format=".0%")]), width="stretch", height=250)
    st.caption(DATA_DICTIONARY[feat])
sidebar_footer()
