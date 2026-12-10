import ast
import re

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.calibration import calibration_curve

from utils import DATA_DICTIONARY, FEATURE_GROUPS, load_bundle, load_csv, sidebar_footer

st.set_page_config(page_title="Validation · Fourth Down", page_icon="✅", layout="wide")
st.title("✅ Validation: how good is the model, really?")
st.markdown(
    "These results come from the full tuning workflow in the project notebook "
    "(`notebooks/Fourth_Down_ML_Workflow.ipynb`). Models were **tuned with walk-forward cross-validation**, then scored "
    "**once** on seasons they never saw."
)

bundle = load_bundle()
BEST = bundle["model_name"]
cv = load_csv("cv_results.csv")
start = load_csv("start_year_results.csv")
report = load_csv("model_report.csv")
tp = load_csv("test_predictions.csv")
imp = load_csv("permutation_importance.csv")
bt = load_csv("backtest.csv")

# ---------- Step 1: training window ----------
st.markdown("### 1 · How far back should we train?")
a, b = st.columns([3, 2])
with a:
    st.altair_chart(alt.Chart(start).mark_line(point=True).encode(
        x=alt.X("start_year:O", title="First training season"),
        y=alt.Y("log_loss:Q", title="Validation log loss", scale=alt.Scale(zero=False)),
        tooltip=["start_year", alt.Tooltip("log_loss", format=".4f")]), width="stretch")
with b:
    st.markdown(
        f"We trained the same model with four different start years and scored each on identical validation seasons. "
        f"**Starting in {bundle['start_year']} was best.** Later start years leave too few training games. "
        "At this sample size, more data beats more-recent data."
    )

# ---------- Step 2: model selection ----------
st.markdown("### 2 · How we picked the model")
st.markdown("We didn't pick a model by gut feel. Every candidate went through the same four steps:")

steps = [
    ("① Line up candidates",
     "Three model types that work differently: **logistic regression** (a simple weighted formula), "
     "**random forest** (many decision trees voting), and **XGBoost** (trees that correct each other's mistakes). "
     "Plus an **Elo-only baseline** each model has to beat."),
    ("② Tune each one",
     "Each model has settings (hyperparameters) that control how complex it is. We tried many combinations "
     "(13 for logistic regression, 20 for random forest, 30 for XGBoost) and kept each model's best."),
    ("③ Score them the same way",
     "Every model was trained on past seasons and tested on the next one (2019 to 2023, five tests). "
     "The scorecard is **log loss**: how far the predicted probabilities were from what actually happened. **Lower is better.**"),
    ("④ Pick, then confirm",
     "We chose the model with the **best (lowest) average score**. Only then did we test it on 2024–26 games "
     "it had never seen, to confirm it holds up."),
]
cols = st.columns(4)
for col, (title, body) in zip(cols, steps):
    with col:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(body)

# --- results chart
cvp = cv.copy()
cvp["lo"], cvp["hi"] = cvp.cv_log_loss - cvp.cv_std, cvp.cv_log_loss + cvp.cv_std
cvp["Role"] = np.where(cvp.model == BEST, "Selected", np.where(cvp.model.str.contains("baseline"), "Baseline", "Candidate"))
chart_col, text_col = st.columns([3, 2])
with chart_col:
    base = alt.Chart(cvp).encode(y=alt.Y("model:N", sort=alt.EncodingSortField("cv_log_loss", order="ascending"), title=None))
    pts = base.mark_point(filled=True, size=160).encode(
        x=alt.X("cv_log_loss:Q", title="Average log loss across 2019–2023 (lower = better)", scale=alt.Scale(zero=False)),
        color=alt.Color("Role:N", scale=alt.Scale(domain=["Selected", "Candidate", "Baseline"],
                                                  range=["#a3e635", "#60a5fa", "#94a3b8"]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["model", alt.Tooltip("cv_log_loss", title="Avg log loss", format=".4f"),
                 alt.Tooltip("cv_std", title="Season-to-season spread", format=".4f")])
    bars = base.mark_rule(strokeWidth=2, opacity=0.5).encode(x="lo:Q", x2="hi:Q", color=alt.Color("Role:N", legend=None))
    st.altair_chart((bars + pts).properties(height=220), width="stretch")
    st.caption("Dots show each model's average score. Lines show how much it moved from season to season.")


def plain_settings(model, raw):
    try:
        d = ast.literal_eval(re.sub(r"np\.float64\(([^)]+)\)", r"\1", str(raw)))
    except Exception:
        return "—"
    if model.startswith("Logistic"):
        c = d.get("logisticregression__C")
        return f"C = {c:.1g} (strong regularization): keeps the formula simple"
    if model.startswith("Random"):
        return f"Shallow trees ({d.get('max_depth')} levels), at least {d.get('min_samples_leaf')} games per leaf"
    if model.startswith("XGBoost"):
        return f"{d.get('n_estimators')} tiny trees (depth {d.get('max_depth')}), slow learning rate ({d.get('learning_rate')})"
    return "—"


with text_col:
    ranked = cv[~cv.model.str.contains("baseline")].sort_values("cv_log_loss")
    best_ll, second = ranked.cv_log_loss.iloc[0], ranked.cv_log_loss.iloc[1]
    base_ll = cv.loc[cv.model.str.contains("baseline"), "cv_log_loss"].iloc[0]
    spread = cv.cv_std.mean()
    st.markdown(
        f"""
**What the results say**
- **All three models beat the Elo-only baseline** ({base_ll:.3f}), so the extra features (efficiency, turnovers, rest, QB changes) add real value.
- **{BEST} scored best ({best_ll:.3f}).** But the three models finished within **{(ranked.cv_log_loss.max() - best_ll):.3f}** of each other, much smaller than the normal season-to-season swing (about {spread:.3f}). **They're effectively tied.**
- **In a tie, we take the simpler model.** {BEST} is easier to explain (each factor gets one clear weight), gives well-calibrated probabilities, and is less likely to overfit.
"""
    )

table = pd.DataFrame({
    "Model": cv.model,
    "Avg log loss (lower = better)": cv.cv_log_loss.map("{:.4f}".format),
    "Settings tuning chose (in plain English)": [plain_settings(m, p) if "baseline" not in m else "No tuning: uses only the Elo rating"
                                                for m, p in zip(cv.model, cv.best_params)],
    "Result": np.where(cv.model == BEST, "✅ Selected",
                       np.where(cv.model.str.contains("baseline"), "Benchmark to beat", "Close, but not better")),
}).sort_values("Avg log loss (lower = better)")
st.dataframe(table, hide_index=True, width="stretch", column_config={
    "Settings tuning chose (in plain English)": st.column_config.TextColumn(width="large")})

st.markdown("#### What each model uses")
st.markdown(
    "**All three models use the same 18 variables**, every one known before kickoff. They differ in **how much they rely "
    "on each one**. The ranks below come from shuffling one variable at a time on the 2024–26 test games and measuring "
    "how much worse the predictions get (1 = the model relies on it most)."
)
fi = load_csv("model_feature_importance.csv")
ranks = fi.pivot(index="feature", columns="model", values="rank")
group_of = {f: g for g, fs in FEATURE_GROUPS.items() for f in fs}
var_table = pd.DataFrame({
    "Variable": [bundle["labels"].get(f, f) for f in ranks.index],
    "Group": [group_of.get(f, "") for f in ranks.index],
    "What it measures": [DATA_DICTIONARY.get(f, "") for f in ranks.index],
    f"{BEST} rank": ranks[BEST].values,
    **{f"{m} rank": ranks[m].values for m in ranks.columns if m != BEST},
}).sort_values(f"{BEST} rank")
st.dataframe(var_table, hide_index=True, width="stretch", height=670, column_config={
    "What it measures": st.column_config.TextColumn(width="large")})
top5 = {m: set(ranks[m].nsmallest(5).index) for m in ranks.columns}
shared_top = set.intersection(*top5.values())
st.markdown(
    f"**All three models agree on what matters most.** Their top five overlap on "
    f"{len(shared_top)} variables: {', '.join(bundle['labels'][f] for f in ranks.loc[list(shared_top), BEST].sort_values().index)}. "
    "Team strength and recent offensive performance drive every model. Weather, neutral site, playoff, and division "
    "flags rank near the bottom for all three. The main difference: the tree models lean more on turnover margin "
    "(ranked 7th and 9th vs. 15th)."
)

st.success(
    f"**Bottom line:** we chose **{BEST}** because it had the best validation score *and* it's the simplest and most "
    "explainable option. Tuning even pushed the complex models toward simple settings (shallow trees, slow learning), "
    "because NFL games are noisy and complicated models just memorize randomness. "
    "We locked in this choice **before** looking at the 2024–26 test results below, so the final test is a fair check.",
    icon="🏁")
with st.expander("Why not switch to XGBoost? It scored slightly better on the test set."):
    st.markdown(
        "On 2024–26, XGBoost edged logistic regression by about 0.002 log loss, a difference within normal noise. "
        "Switching models *after* seeing test results would be cherry-picking: we'd be tuning to the test set, and "
        "its score would no longer be an honest estimate of future performance. The rule is: **choose with validation, "
        "confirm with test, and don't go back.**"
    )

# ---------- Step 3: test results ----------
st.markdown(f"### 3 · Final test on unseen seasons ({', '.join(map(str, bundle['test_seasons']))})")
rep = report.drop(columns=["brier"], errors="ignore").copy()
rep["Highlight"] = np.where(rep.model == BEST, "Selected model",
                            np.where(rep.model.str.contains("market"), "Benchmark", ""))
st.dataframe(rep.rename(columns={"model": "Model", "log_loss": "Log loss", "auc": "AUC", "accuracy": "Accuracy"})
             .round(4), hide_index=True, width="stretch")
m = report.set_index("model")
st.markdown(
    f"- The selected model scores **{m.loc[BEST, 'accuracy']:.1%} accuracy** and **{m.loc[BEST, 'log_loss']:.3f} log loss** on new games, "
    f"close to its cross-validation score, so it **isn't overfit**.\n"
    f"- It clearly beats always picking the home team ({m.loc['Home-team prior', 'accuracy']:.1%}) and the Elo baseline.\n"
    f"- **The betting market is sharper** ({m.loc['Betting market (closing)', 'accuracy']:.1%} accuracy, "
    f"{m.loc['Betting market (closing)', 'log_loss']:.3f} log loss). Closing lines include injuries, weather forecasts, and news."
)

# ---------- Step 4: calibration ----------
st.markdown("### 4 · Calibration: can you trust the percentages?")
c1, c2 = st.columns([3, 2])
t = tp.dropna(subset=["market_prob"])
rows = []
for name, col in [(BEST, BEST), ("Betting market", "market_prob")]:
    fr, mp = calibration_curve(t.home_win, t[col], n_bins=8, strategy="quantile")
    rows += [{"Source": name, "Predicted": x, "Actual": y} for x, y in zip(mp, fr)]
cal = pd.DataFrame(rows)
with c1:
    diag = alt.Chart(pd.DataFrame({"x": [0.15, 0.9], "y": [0.15, 0.9]})).mark_line(strokeDash=[4, 4], color="gray").encode(x="x", y="y")
    pts = alt.Chart(cal).mark_line(point=True).encode(
        x=alt.X("Predicted:Q", title="Predicted home win probability", axis=alt.Axis(format="%")),
        y=alt.Y("Actual:Q", title="Actual home win rate", axis=alt.Axis(format="%")),
        color="Source:N", tooltip=["Source", alt.Tooltip("Predicted", format=".1%"), alt.Tooltip("Actual", format=".1%")])
    st.altair_chart(diag + pts, width="stretch")
with c2:
    st.markdown(
        "Games are grouped by predicted probability, then compared with how often the home team actually won. "
        "Points on the dashed line mean **a 70% prediction wins about 70% of the time**. Both the model and the market track "
        "the line closely. The model is a bit noisier than the market, which matches its slightly higher log loss."
    )

# ---------- Step 5: importance ----------
st.markdown("### 5 · What drives the predictions?")
i1, i2 = st.columns([3, 2])
with i1:
    imp["label"] = imp.feature.map(lambda f: bundle["labels"].get(f, f))
    st.altair_chart(alt.Chart(imp).mark_bar().encode(
        x=alt.X("importance:Q", title="Increase in log loss when the feature is shuffled"),
        y=alt.Y("label:N", sort="-x", title=None),
        tooltip=["feature", alt.Tooltip("importance", format=".4f")]), width="stretch")
with i2:
    st.markdown(
        "**Permutation importance:** scramble one feature on the test set and see how much worse predictions get. "
        "**Elo rating** dominates, followed by **offensive success rate** and **recent point differential**. "
        "Weather, dome, and division features add almost nothing; a leaner model could drop them."
    )
    lr = bundle["explainer"].named_steps["logisticregression"]
    coef = pd.DataFrame({"Feature": bundle["features"], "Coefficient (per 1 SD)": lr.coef_[0]}) \
        .sort_values("Coefficient (per 1 SD)", key=abs, ascending=False).head(8)
    st.dataframe(coef.round(3), hide_index=True, width="stretch")
    st.caption("Positive coefficients push toward a home win; negative toward an away win.")

# ---------- Step 6: decision ----------
st.markdown("### 6 · Decision test: should you bet the model's edges?")
d1, d2 = st.columns([3, 2])
with d1:
    st.dataframe(bt.rename(columns={"min_edge": "Min. edge vs market", "bets": "Bets", "win_rate": "Win rate",
                                    "profit_$": "Profit ($100/bet)", "ROI": "ROI"}).round(3),
                 hide_index=True, width="stretch")
with d2:
    st.error(
        "**No.** Betting every game where the model disagrees with the market loses money at every threshold, "
        "and **larger disagreements lose more**. A big gap usually means the market is pricing in news the model can't see "
        "(injuries, benchings, resting starters).", icon="📉")
    st.markdown("**How the app uses this:** large gaps are flagged as **\"check the news\"** on the This Week page, not as picks.")
sidebar_footer()
