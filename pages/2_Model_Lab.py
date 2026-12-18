import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from utils import FEATURE_GROUPS, load_bundle, load_games, score, sidebar_footer, walk_forward_cv

st.set_page_config(page_title="Model Lab · Fourth Down", page_icon="🧪", layout="wide")
st.title("🧪 Build a model")

games = load_games()
bundle = load_bundle()
LABELS = bundle["labels"]
TEST_SEASONS = bundle["test_seasons"]
dev = games[~games.season.isin(TEST_SEASONS)]
test = games[games.season.isin(TEST_SEASONS)]

st.info(
    "**How it works:** pick a model in the sidebar, then click **Try this model**. It trains on past seasons and predicts "
    "the next one, five times (2019–2023), just like real use. Your model has to beat the **baseline**, "
    "which only knows each team's overall strength (Elo).", icon="💡")

with st.expander("📖 The three models, in plain English"):
    st.markdown(
        """
| Model | How it works | Good at | Watch out for |
|---|---|---|---|
| **Logistic regression** | A weighted formula: each stat gets one weight | Easy to explain; honest percentages | Misses complex patterns |
| **Random forest** | Hundreds of decision trees vote | Finds patterns a formula misses | Harder to explain |
| **XGBoost** | Trees built one after another, each fixing the last one's mistakes | Often the most accurate on spreadsheet-style data | Memorizes noise if the trees are too deep |

**Scores:** **Accuracy** = share of games where the favorite won. **Prediction error (log loss)** = how far the percentages were from what happened; it punishes confident wrong picks. **Lower error is better.**
"""
    )

# ---------------- Sidebar ----------------
SHORT = {"Logistic regression": "logistic regression", "Random forest": "random forest", "XGBoost": "XGBoost"}
NAMES = {"Logistic regression": "Simple formula", "Random forest": "Forest of trees", "XGBoost": "Boosted trees"}
st.sidebar.header("1 · Pick a model")
model_type = st.sidebar.radio("Model", list(NAMES), captions=list(NAMES.values()), label_visibility="collapsed")

# Values shown on the slider and tested by the tuning sweep (same list, so any best value can be selected)
C_VALUES = [0.001, 0.003, 0.005, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]

st.sidebar.header("2 · Adjust its settings")
more = {}
if model_type == "Logistic regression":
    params = {"C": st.sidebar.select_slider(
        "Simplicity (C): lower = simpler model", options=C_VALUES, value=0.005,
        help="Lower C forces a simpler formula (more regularization). 0.005 is the value our full tuning picked.")}
elif model_type == "Random forest":
    params = {"max_depth": st.sidebar.slider("Tree depth: deeper = more complex", 2, 12, 4),
              "n_estimators": st.sidebar.slider("Number of trees", 50, 500, 200, 50)}
    with st.sidebar.expander("More settings"):
        params["min_samples_leaf"] = st.slider("Min games per leaf", 1, 150, 10)
        params["max_features"] = st.select_slider("Stats tried per split", ["sqrt", 0.3, 0.5, 0.7, 1.0], "sqrt")
else:
    params = {"max_depth": st.sidebar.slider("Tree depth: deeper = more complex", 1, 8, 2),
              "learning_rate": st.sidebar.select_slider("Learning speed: slower = more careful",
                                                        [0.005, 0.01, 0.02, 0.05, 0.1, 0.2], 0.02)}
    with st.sidebar.expander("More settings"):
        params["n_estimators"] = st.slider("Number of trees", 50, 800, 200, 50)
        params["min_child_weight"] = st.slider("Min child weight", 1, 30, 5)
        params["subsample"] = st.slider("Share of games per tree", 0.5, 1.0, 0.85, 0.05)
        params["colsample_bytree"] = st.slider("Share of stats per tree", 0.3, 1.0, 0.5, 0.05)

with st.sidebar.expander("Advanced: training data and stats"):
    start_year = st.slider("First training season", int(games.season.min()), 2016, int(bundle["start_year"]))
    val_seasons = st.multiselect("Seasons to test on", [s for s in range(2014, min(TEST_SEASONS))],
                                 default=bundle["cv_seasons"])
    features = []
    for group, feats in FEATURE_GROUPS.items():
        st.markdown(f"**{group}**")
        for f in feats:
            if st.checkbox(LABELS.get(f, f), value=True, key=f"feat_{f}"):
                features.append(f)


def make_model(mtype, p):
    if mtype == "Logistic regression":
        return lambda: make_pipeline(StandardScaler(), LogisticRegression(C=p["C"], max_iter=3000))
    if mtype == "Random forest":
        return lambda: RandomForestClassifier(random_state=42, n_jobs=-1, **p)
    return lambda: XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1, verbosity=0, **p)


if not features or not val_seasons:
    st.warning("Select at least one stat and one test season under **Advanced** in the sidebar.")
    st.stop()

baseline_factory = lambda: make_pipeline(StandardScaler(), LogisticRegression())
tab1, tab2, tab3 = st.tabs(["① Try it", "② Tune a setting", "③ Test model"])

# ---------------- Tab 1 ----------------
with tab1:
    st.markdown(f"**{model_type}** with {len(features)} stats, trained from {start_year}.")
    if st.button("▶ Try this model", type="primary"):
        with st.spinner("Training one model per season…"):
            folds, _ = walk_forward_cv(make_model(model_type, params), dev, features, sorted(val_seasons), start_year)
            base, _ = walk_forward_cv(baseline_factory, dev, ["elo_diff"], sorted(val_seasons), start_year)
        st.session_state["cv"] = (folds, base, model_type)

    if "cv" in st.session_state:
        folds, base, mt = st.session_state["cv"]
        mean, bmean = folds.mean(numeric_only=True), base.mean(numeric_only=True)
        beat = mean["Log loss"] < bmean["Log loss"]
        (st.success if beat else st.warning)(
            f"**{'✅ Beats the baseline' if beat else '⚠️ Does not beat the baseline'}** on prediction error "
            f"({mean['Log loss']:.3f} vs. {bmean['Log loss']:.3f}, lower is better). "
            + ("Its win percentages are closer to what actually happened." if beat else
               "Try a simpler setting: a lower simplicity value, shallower trees, or slower learning."))
        k1, k2 = st.columns(2)
        k1.metric("Picked the winner", f"{mean['Accuracy']:.1%}", f"{mean['Accuracy'] - bmean['Accuracy']:+.1%} vs baseline")
        k2.metric("Prediction error (lower = better)", f"{mean['Log loss']:.3f}",
                  f"{mean['Log loss'] - bmean['Log loss']:+.3f} vs baseline", delta_color="inverse")
        comp = pd.concat([folds.assign(Model=f"Your {SHORT[mt]}"), base.assign(Model="Baseline (Elo only)")])
        st.altair_chart(alt.Chart(comp).mark_line(point=True).encode(
            x=alt.X("Validation season:O", title="Season predicted", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Log loss:Q", scale=alt.Scale(zero=False), title="Prediction error"),
            color=alt.Color("Model:N", scale=alt.Scale(range=["#94a3b8", "#a3e635"]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Model", "Validation season", alt.Tooltip("Log loss", format=".3f")]),
            width="stretch", height=300)
        st.caption("Each point is one season the model had never seen. We judge models by prediction error, not just "
                   "picks, because the app shows win percentages. A model can pick slightly fewer winners but still give "
                   "more honest percentages.")
        with st.expander("Details: season-by-season scores"):
            st.dataframe(folds.round(3), hide_index=True, width="stretch")

# ---------------- Tab 2 ----------------
SWEEPS = {
    "Logistic regression": {"Simplicity (C)": ("C", C_VALUES)},
    "Random forest": {"Tree depth": ("max_depth", [2, 3, 4, 6, 8, 12]),
                      "Min games per leaf": ("min_samples_leaf", [1, 5, 10, 25, 50, 100])},
    "XGBoost": {"Tree depth": ("max_depth", [1, 2, 3, 4, 6]),
                "Learning speed": ("learning_rate", [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]),
                "Number of trees": ("n_estimators", [50, 100, 200, 400, 800])},
}
with tab2:
    st.markdown("Try one setting at several values and see which predicts best. "
                "**Too simple misses patterns; too complex memorizes noise.** The best value is at the bottom of the curve.")
    options = SWEEPS[model_type]
    label = st.radio("Setting to tune", list(options), horizontal=True) if len(options) > 1 else list(options)[0]
    pname, values = options[label]
    st.caption(f"Testing {label} = {', '.join(map(str, values))}")
    if st.button("▶ Tune it", type="primary"):
        rows, bar = [], st.progress(0.0)
        for i, v in enumerate(values):
            f, _ = walk_forward_cv(make_model(model_type, {**params, pname: v}), dev, features, sorted(val_seasons), start_year)
            rows.append({pname: v, "Log loss": f["Log loss"].mean()})
            bar.progress((i + 1) / len(values))
        st.session_state["sweep"] = (pd.DataFrame(rows), pname, label, model_type)
    if "sweep" in st.session_state and st.session_state["sweep"][3] == model_type:
        sw, pn, lab, _ = st.session_state["sweep"]
        best_v = sw.loc[sw["Log loss"].idxmin(), pn]
        xscale = alt.Scale(type="log") if pn in ("C", "learning_rate") else alt.Scale()
        line = alt.Chart(sw).mark_line(point=True, color="#a3e635").encode(
            x=alt.X(f"{pn}:Q", scale=xscale, title=lab),
            y=alt.Y("Log loss:Q", scale=alt.Scale(zero=False), title="Prediction error (lower = better)"),
            tooltip=[pn, alt.Tooltip("Log loss", format=".3f")])
        rule = alt.Chart(pd.DataFrame({pn: [best_v]})).mark_rule(strokeDash=[4, 4], color="gray").encode(x=f"{pn}:Q")
        st.altair_chart((line + rule), width="stretch", height=280)
        st.success(f"**Best value for {lab}: {best_v}.** Set it in the sidebar, then click **Try this model** again.")

# ---------------- Tab 3 ----------------
with tab3:
    st.markdown(f"**Test model** uses {', '.join(map(str, TEST_SEASONS))} games we set aside and never used for tuning. "
                "**Run it once, after you're done tuning.** Re-running it until the score looks good would make it "
                "an unfair check.")
    if st.button("▶ Test model"):
        tr = dev[dev.season >= start_year]
        mdl = make_model(model_type, params)().fit(tr[features], tr["home_win"])
        t = test.dropna(subset=["market_prob"])
        yours = score(t.home_win.values, mdl.predict_proba(t[features])[:, 1])
        market = score(t.home_win.values, t.market_prob.values)
        e1, e2 = st.columns(2)
        e1.metric(f"Your {SHORT[model_type]}", f"{yours['Accuracy']:.1%}", "picked the winner", delta_color="off")
        e2.metric("Betting odds", f"{market['Accuracy']:.1%}", "picked the winner", delta_color="off")
        st.markdown(
            f"On **{len(t):,} games it had never seen**, your model picked the winner **{yours['Accuracy']:.1%}** of the time. "
            + ("The betting odds did better, which is expected: they include injuries and news the model can't see."
               if market["Log loss"] < yours["Log loss"] else
               "That beats the betting odds. Impressive, but make sure it holds up across more seasons before trusting it."))
        with st.expander("Details: all scores"):
            st.dataframe(pd.DataFrame([{"Model": f"Your {SHORT[model_type]}", **yours},
                                       {"Model": "Betting odds", **market}]).round(3), hide_index=True, width="stretch")
sidebar_footer()
