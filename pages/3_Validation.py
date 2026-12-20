import ast
import re

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.calibration import calibration_curve

from utils import DATA_DICTIONARY, FEATURE_GROUPS, load_bundle, load_csv, sidebar_footer

st.set_page_config(page_title="Validation · Fourth Down", page_icon="✅", layout="wide")
st.title("✅ Check the results")

bundle = load_bundle()
BEST = bundle["model_name"]
LABELS = bundle["labels"]
cv = load_csv("cv_results.csv")
start = load_csv("start_year_results.csv")
report = load_csv("model_report.csv")
m = report.set_index("model")
tp = load_csv("test_predictions.csv")
imp = load_csv("permutation_importance.csv")
bt = load_csv("backtest.csv")
fi = load_csv("model_feature_importance.csv")
inj = load_csv("injury_comparison.csv")
TEST = ", ".join(map(str, bundle["test_seasons"]))

st.info(
    f"**The takeaway:** on {TEST} games the model never saw, it picked the winner **{m.loc[BEST, 'accuracy']:.0%}** of the time. "
    f"That beats always picking the home team (**{m.loc['Home-team prior', 'accuracy']:.0%}**), "
    f"but trails the betting odds (**{m.loc['Betting market (closing)', 'accuracy']:.0%}**), which know about injuries and news.",
    icon="💡")
c1, c2, c3 = st.columns(3)
c1.metric("Always pick the home team", f"{m.loc['Home-team prior', 'accuracy']:.0%}")
c2.metric(f"Our model ({BEST.lower()})", f"{m.loc[BEST, 'accuracy']:.0%}")
c3.metric("Betting odds", f"{m.loc['Betting market (closing)', 'accuracy']:.0%}")
st.caption(f"Share of games where the favorite actually won · test seasons {TEST}")

# ---------- 1: model selection ----------
st.markdown("### 1 · How we picked the model")
steps = [
    ("① Try 3 models", "A simple formula (logistic regression), a forest of decision trees, and XGBoost. "
                       "Plus a bare-bones baseline that only knows team strength (Elo)."),
    ("② Tune each one", "Try many settings for each model and keep the best version."),
    ("③ Test fairly", "Train on past seasons, predict the next one. Repeat for 2019–2023."),
    ("④ Pick, then confirm", "Choose the best score, then check it once on 2024–26 games it never saw."),
]
for col, (title, body) in zip(st.columns(4), steps):
    with col:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(body)

cvp = cv.copy()
cvp["Role"] = np.where(cvp.model == BEST, "Picked", np.where(cvp.model.str.contains("baseline"), "Baseline", "Close"))
a, b = st.columns([3, 2])
with a:
    st.altair_chart(alt.Chart(cvp).mark_circle(size=320, opacity=1).encode(
        x=alt.X("cv_log_loss:Q", title="Prediction error (log loss): further left = better", scale=alt.Scale(zero=False, padding=20), axis=alt.Axis(format=".3f", tickCount=4)),
        y=alt.Y("model:N", sort=alt.EncodingSortField("cv_log_loss", order="ascending"), title=None,
                axis=alt.Axis(labelLimit=200, labelOverlap=False)),
        color=alt.Color("Role:N", scale=alt.Scale(domain=["Picked", "Close", "Baseline"],
                                                  range=["#a3e635", "#60a5fa", "#94a3b8"]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["model", alt.Tooltip("cv_log_loss", title="Log loss", format=".3f")]),
        width="stretch", height=260)
with b:
    st.markdown(
        f"- **All three models beat the baseline**, so the extra stats help.\n"
        f"- **The three finished in a near tie.**\n"
        f"- **So we picked the simplest one, {BEST.lower()}.** It's the easiest to explain and least likely to memorize noise.")

with st.expander("Details: settings, training window, and the test check"):
    def plain_settings(model, raw):
        try:
            d = ast.literal_eval(re.sub(r"np\.float64\(([^)]+)\)", r"\1", str(raw)))
        except Exception:
            return "No tuning: uses only the Elo rating"
        if model.startswith("Logistic"):
            return f"C = {d.get('logisticregression__C'):.1g} (strong regularization): keeps the formula simple"
        if model.startswith("Random"):
            return f"Shallow trees ({d.get('max_depth')} levels), at least {d.get('min_samples_leaf')} games per leaf"
        if model.startswith("XGBoost"):
            return f"{d.get('n_estimators')} tiny trees (depth {d.get('max_depth')}), slow learning rate ({d.get('learning_rate')})"
        return "—"
    st.dataframe(pd.DataFrame({
        "Model": cv.model,
        "Log loss (lower = better)": cv.cv_log_loss.map("{:.4f}".format),
        "Season-to-season spread": cv.cv_std.map("{:.4f}".format),
        "Best settings found": [plain_settings(mm, p) for mm, p in zip(cv.model, cv.best_params)],
    }).sort_values("Log loss (lower = better)"), hide_index=True, width="stretch")
    st.markdown(
        f"- The three models are within **{cv[~cv.model.str.contains('baseline')].cv_log_loss.agg(np.ptp):.3f}** of each other, "
        f"smaller than the normal season-to-season swing (about **{cv.cv_std.mean():.3f}**). That's why we call it a tie.\n"
        f"- **Training window:** we tested starting in {', '.join(map(str, start.start_year))}. "
        f"Starting in **{bundle['start_year']}** was best, because more data beat more-recent data.\n"
        + (f"- **Test check:** {BEST.lower()} also scored best on the 2024–26 test, so validation and test agree. "
           "We picked it *before* looking at the test, and would have kept it either way: switching after seeing test results "
           "would be cherry-picking." if m.drop(index=["Betting market (closing)"]).accuracy.idxmax() == BEST or
           m.drop(index=["Betting market (closing)"]).log_loss.idxmin() == BEST else
           "- **Why not switch models after the test?** Another model edged ahead on the test seasons by a tiny margin. "
           "Switching after seeing test results would be cherry-picking. Choose with validation, confirm with the test, don't go back."))

# ---------- 2: injuries ----------
st.markdown("### 2 · Did adding injury reports help?")
ib = inj[inj.model == BEST].set_index("features")
w_acc, wo_acc = ib.loc["With injuries", "test_accuracy"], ib.loc["Without injuries", "test_accuracy"]
odds_acc = m.loc["Betting market (closing)", "accuracy"]
bars = pd.DataFrame({"Version": ["Without injuries", "With injuries", "Betting odds"],
                     "Accuracy": [wo_acc, w_acc, odds_acc]})
a, b = st.columns([3, 2])
with a:
    base = alt.Chart(bars).encode(
        y=alt.Y("Version:N", sort=None, title=None, axis=alt.Axis(labelLimit=200)),
        x=alt.X("Accuracy:Q", title="Picked the winner, 2024–26 test games", axis=alt.Axis(format=".0%", tickCount=5),
                scale=alt.Scale(domain=[0.64, 0.69])))
    dots = base.mark_circle(size=320, opacity=1).encode(
        color=alt.Color("Version:N", scale=alt.Scale(domain=["Without injuries", "With injuries", "Betting odds"],
                                                     range=["#94a3b8", "#a3e635", "#60a5fa"]), legend=None),
        tooltip=["Version", alt.Tooltip("Accuracy", format=".1%")])
    labels = base.mark_text(dy=-16, fontSize=13, color="#e5e7eb").encode(text=alt.Text("Accuracy:Q", format=".1%"))
    st.altair_chart(dots + labels, width="stretch", height=200)
    st.caption("The axis is zoomed in to 64–69% so the differences are visible.")
with b:
    helped = ib.loc["With injuries", "cv_log_loss"] < ib.loc["Without injuries", "cv_log_loss"]
    st.markdown(
        f"**{'Yes.' if helped else 'Not much.'}** We added four stats from the official injury report: "
        "whether each team's **starting QB is out**, and how many **offensive and defensive starters** are out.\n\n"
        f"- It picked the winner **{wo_acc:.1%} → {w_acc:.1%}** of the time on 2024–26 games.\n"
        f"- That closes about **{(w_acc - wo_acc) / max(odds_acc - wo_acc, 1e-9):.0%} of the gap** to the betting odds.\n"
        "- The odds still lead because they see Sunday-morning scratches and late news the report misses.")
with st.expander("Details: the fair test for every model"):
    st.markdown("Each model was re-tuned the exact same way with and without the injury stats. "
                "**Validation (2019–23) decides; the 2024–26 test only confirms.**")
    st.dataframe(inj.assign(
        cv_log_loss=inj.cv_log_loss.map("{:.4f}".format), test_log_loss=inj.test_log_loss.map("{:.4f}".format),
        test_accuracy=inj.test_accuracy.map("{:.1%}".format)).rename(columns={
            "model": "Model", "features": "Version", "cv_log_loss": "Validation error (lower = better)",
            "test_log_loss": "Test error", "test_accuracy": "Test: picked the winner"}),
        hide_index=True, width="stretch")

# ---------- 3: what drives predictions ----------
st.markdown("### 3 · What the model pays attention to")
imp["label"] = imp.feature.map(lambda f: LABELS.get(f, f))
top = imp.sort_values("importance", ascending=False).head(6)
a, b = st.columns([3, 2])
with a:
    st.altair_chart(alt.Chart(top).mark_bar(color="#a3e635").encode(
        x=alt.X("importance:Q", title="How much worse predictions get without it", axis=alt.Axis(labels=False, ticks=False)),
        y=alt.Y("label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=300)),
        tooltip=["label"]), width="stretch", height=220)
with b:
    st.markdown("**Overall team strength (Elo) matters most,** followed by recent offense and scoring margin.\n\n"
                "**All three models agree on the top three.** The new injury stats rank right behind them: offensive "
                "starters out and a starting QB out. Weather, venue, and division games barely matter.")

with st.expander(f"Details: all {len(bundle['features'])} variables, ranked in each model"):
    ranks = fi.pivot(index="feature", columns="model", values="rank")
    group_of = {f: g for g, fs in FEATURE_GROUPS.items() for f in fs}
    st.dataframe(pd.DataFrame({
        "Variable": [LABELS.get(f, f) for f in ranks.index],
        "Group": [group_of.get(f, "") for f in ranks.index],
        "What it measures": [DATA_DICTIONARY.get(f, "") for f in ranks.index],
        f"{BEST} rank": ranks[BEST].values,
        **{f"{mm} rank": ranks[mm].values for mm in ranks.columns if mm != BEST},
    }).sort_values(f"{BEST} rank"), hide_index=True, width="stretch", height=670,
        column_config={"What it measures": st.column_config.TextColumn(width="large")})
    st.caption("Rank 1 = the variable the model relies on most. Measured by shuffling one variable at a time "
               "on the test games and seeing how much worse the predictions get.")

# ---------- 4: calibration ----------
st.markdown("### 4 · Can you trust the percentages?")
t = tp.dropna(subset=["market_prob"])
rows = []
for name, col in [("Our model", BEST), ("Betting odds", "market_prob")]:
    fr, mp = calibration_curve(t.home_win, t[col], n_bins=8, strategy="quantile")
    rows += [{"Source": name, "Predicted": x, "Actual": y} for x, y in zip(mp, fr)]
cal = pd.DataFrame(rows)
a, b = st.columns([3, 2])
with a:
    diag = alt.Chart(pd.DataFrame({"x": [0.15, 0.9], "y": [0.15, 0.9]})).mark_line(strokeDash=[4, 4], color="gray").encode(x="x", y="y")
    pts = alt.Chart(cal).mark_line(point=True).encode(
        x=alt.X("Predicted:Q", title="What the model said (home win %)", axis=alt.Axis(format="%")),
        y=alt.Y("Actual:Q", title="What actually happened", axis=alt.Axis(format="%")),
        color=alt.Color("Source:N", scale=alt.Scale(range=["#94a3b8", "#a3e635"]), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Source", alt.Tooltip("Predicted", format=".0%"), alt.Tooltip("Actual", format=".0%")])
    st.altair_chart((diag + pts), width="stretch", height=300)
with b:
    st.markdown("**Yes.** When the model says a team has a **70%** chance, that team wins about **70%** of the time.\n\n"
                "Points close to the dashed line mean the percentages are honest.")

# ---------- 5: decision ----------
st.markdown("### 5 · Should you bet when the model disagrees with the odds?")
b2 = bt.copy()
b2["Gap"] = ["Any"] + [f"{x.rstrip('%')}+ pts" for x in b2.min_edge.iloc[1:]]
a, b = st.columns([3, 2])
with a:
    st.altair_chart(alt.Chart(b2).mark_bar(color="#f87171").encode(
        x=alt.X("Gap:N", sort=None, title="Bet only when the model and odds differ by…", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("ROI:Q", title="Return on $100 bets", axis=alt.Axis(format="%")),
        tooltip=["Gap", alt.Tooltip("ROI", format=".1%"), alt.Tooltip("bets", title="Bets")]), width="stretch", height=260)
with b:
    st.error("**No. Every strategy lost money, and bigger disagreements lost more.** A big gap usually means the "
             "odds know something the model can't see, like an injury.", icon="📉")
    st.markdown("That's why the **This Week** page flags big gaps as **\"check the news\"** instead of picks.")

with st.expander("Details: full test-set scores"):
    st.dataframe(report.drop(columns=["brier"], errors="ignore").rename(columns={
        "model": "Model", "log_loss": "Log loss (lower = better)", "auc": "AUC (higher = better)", "accuracy": "Accuracy"})
        .round(3), hide_index=True, width="stretch")
    st.caption("Log loss scores how close the percentages were to what happened. "
               "AUC scores how well the model ranks likely winners above likely losers.")
sidebar_footer()
