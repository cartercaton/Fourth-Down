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
st.title("🧪 Model Lab")
st.markdown(
    "Build and tune your own win-probability model. Choose a model, its settings, and its features, then test it with "
    "**walk-forward cross-validation**: train on every season before year *X*, predict year *X*, and repeat. "
    "This mirrors real use, where you only ever predict the future from the past."
)

games = load_games()
bundle = load_bundle()
ALL_FEATURES = bundle["features"]
TEST_SEASONS = bundle["test_seasons"]
dev = games[~games.season.isin(TEST_SEASONS)]
test = games[games.season.isin(TEST_SEASONS)]

with st.expander("📖 Which model should I pick? And what do the metrics mean?"):
    st.markdown(
        """
| Model | How it works | Strengths | Watch out for |
|---|---|---|---|
| **Logistic regression** | Weighted sum of features → probability | Interpretable, well-calibrated, hard to overfit | Can't capture interactions on its own |
| **Random forest** | Averages many decision trees, each trained on random samples | Captures non-linear patterns; robust | Less interpretable; probabilities can be under-confident |
| **XGBoost** | Builds trees one after another, each fixing the last one's errors | Often the strongest on tabular data | Overfits easily; needs careful tuning |

**Metrics** (lower is better for the first two):
- **Log loss** heavily penalizes *confident wrong* predictions. It's the main metric because the app sells probabilities.
- **Brier score** is the mean squared error of the probability. 0.25 = a coin flip.
- **AUC** measures how well the model ranks winners above losers (0.5 = random, 1 = perfect).
- **Accuracy** is the percentage of games where the >50% side won. It's easy to read but ignores confidence.
"""
    )

# ---------------- Controls ----------------
st.sidebar.header("1 · Model")
model_type = st.sidebar.radio("Model family", ["Logistic regression", "Random forest", "XGBoost"])

st.sidebar.header("2 · Hyperparameters")
if model_type == "Logistic regression":
    logC = st.sidebar.slider("log₁₀(C): regularization", -3.0, 1.0, -2.3, 0.1,
                             help="Smaller C = stronger regularization (simpler model). Larger C = fits the training data more closely.")
    params = {"C": 10 ** logC}
    st.sidebar.caption(f"C = {params['C']:.4f}")
elif model_type == "Random forest":
    params = {"n_estimators": st.sidebar.slider("Number of trees", 50, 500, 200, 50),
              "max_depth": st.sidebar.slider("Max depth", 2, 12, 4, help="Deeper trees capture more detail but overfit."),
              "min_samples_leaf": st.sidebar.slider("Min samples per leaf", 1, 150, 10, help="Larger = smoother, less overfitting."),
              "max_features": st.sidebar.select_slider("Features tried per split", ["sqrt", 0.3, 0.5, 0.7, 1.0], "sqrt")}
else:
    params = {"n_estimators": st.sidebar.slider("Boosting rounds", 50, 800, 200, 50),
              "learning_rate": st.sidebar.select_slider("Learning rate", [0.005, 0.01, 0.02, 0.05, 0.1, 0.2], 0.02,
                                                        help="Smaller = more cautious steps; needs more rounds."),
              "max_depth": st.sidebar.slider("Max tree depth", 1, 8, 2),
              "min_child_weight": st.sidebar.slider("Min child weight", 1, 30, 5),
              "subsample": st.sidebar.slider("Row subsample", 0.5, 1.0, 0.85, 0.05),
              "colsample_bytree": st.sidebar.slider("Column subsample", 0.3, 1.0, 0.5, 0.05)}

st.sidebar.header("3 · Training window")
start_year = st.sidebar.slider("First training season", int(games.season.min()), 2016, int(bundle["start_year"]),
                               help="Older seasons add data but the game has changed. Test it!")
val_seasons = st.sidebar.multiselect("Validation seasons (walk-forward folds)",
                                     [s for s in range(2014, min(TEST_SEASONS))], default=bundle["cv_seasons"])

st.sidebar.header("4 · Features")
features = []
for group, feats in FEATURE_GROUPS.items():
    with st.sidebar.expander(group, expanded=False):
        for f in feats:
            if st.checkbox(f, value=True, key=f"feat_{f}"):
                features.append(f)


def make_model(mtype, p):
    if mtype == "Logistic regression":
        return lambda: make_pipeline(StandardScaler(), LogisticRegression(C=p["C"], max_iter=3000))
    if mtype == "Random forest":
        return lambda: RandomForestClassifier(random_state=42, n_jobs=-1, **p)
    return lambda: XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1, verbosity=0, **p)


if not features or not val_seasons:
    st.warning("Select at least one feature and one validation season in the sidebar.")
    st.stop()

baseline_factory = lambda: make_pipeline(StandardScaler(), LogisticRegression())

tab1, tab2, tab3 = st.tabs(["① Cross-validate", "② Tuning sweep", "③ Final test"])

# ---------------- Tab 1: CV ----------------
with tab1:
    st.markdown(f"**{model_type}** · {len(features)} features · trained from {start_year} · "
                f"validated on {', '.join(map(str, sorted(val_seasons)))}")
    if st.button("Run walk-forward cross-validation", type="primary"):
        with st.spinner("Training one model per validation season…"):
            folds, _ = walk_forward_cv(make_model(model_type, params), dev, features, sorted(val_seasons), start_year)
            base, _ = walk_forward_cv(baseline_factory, dev, ["elo_diff"], sorted(val_seasons), start_year)
        st.session_state["cv"] = (folds, base, model_type)

    if "cv" in st.session_state:
        folds, base, mt = st.session_state["cv"]
        mean, bmean = folds.mean(numeric_only=True), base.mean(numeric_only=True)
        k = st.columns(4)
        for col, m, better_low in zip(k, ["Log loss", "Brier", "AUC", "Accuracy"], [True, True, False, False]):
            diff = mean[m] - bmean[m]
            col.metric(m, f"{mean[m]:.4f}" if m != "Accuracy" else f"{mean[m]:.1%}",
                       f"{diff:+.4f} vs Elo baseline" if m != "Accuracy" else f"{diff:+.1%} vs Elo baseline",
                       delta_color="inverse" if better_low else "normal")
        comp = pd.concat([folds.assign(Model=mt), base.assign(Model="Elo-only baseline")])
        st.altair_chart(alt.Chart(comp).mark_line(point=True).encode(
            x=alt.X("Validation season:O"),
            y=alt.Y("Log loss:Q", scale=alt.Scale(zero=False), title="Log loss (lower = better)"),
            color=alt.Color("Model:N", legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Model", "Validation season", alt.Tooltip("Log loss", format=".4f")]), width="stretch")
        st.dataframe(folds.round(4), hide_index=True, width="stretch")
        beat = mean["Log loss"] < bmean["Log loss"]
        st.markdown(
            f"**Interpretation:** across {len(folds)} held-out seasons this model averages **{mean['Log loss']:.4f} log loss**, "
            f"{'better' if beat else 'worse'} than the Elo-only baseline ({bmean['Log loss']:.4f}). "
            + ("The extra features and settings add real predictive value. " if beat else
               "The extra complexity isn't paying off. Try more regularization, shallower trees, or fewer features. ")
            + f"Fold-to-fold variation (std = {folds['Log loss'].std():.4f}) shows how much any single season can swing the result, "
              "so small differences between models may just be noise."
        )

# ---------------- Tab 2: sweep ----------------
with tab2:
    st.markdown("Vary **one hyperparameter** while holding the others fixed, and watch validation log loss. "
                "The best value sits at the bottom of the curve: to the left the model **underfits**, to the right it **overfits** (or vice versa).")
    sweeps = {"Logistic regression": ("C", list(np.round(np.logspace(-3, 1, 9), 5))),
              "Random forest": ("max_depth", [2, 3, 4, 6, 8, 12]),
              "XGBoost": ("max_depth", [1, 2, 3, 4, 6])}
    pname, values = sweeps[model_type]
    if model_type == "XGBoost":
        pname = st.radio("Parameter to sweep", ["max_depth", "learning_rate", "n_estimators"], horizontal=True)
        values = {"max_depth": [1, 2, 3, 4, 6], "learning_rate": [0.005, 0.01, 0.02, 0.05, 0.1, 0.2],
                  "n_estimators": [50, 100, 200, 400, 800]}[pname]
    elif model_type == "Random forest":
        pname = st.radio("Parameter to sweep", ["max_depth", "min_samples_leaf"], horizontal=True)
        values = {"max_depth": [2, 3, 4, 6, 8, 12], "min_samples_leaf": [1, 5, 10, 25, 50, 100]}[pname]
    st.caption(f"Sweeping **{pname}** over {values}")
    if st.button("Run tuning sweep", type="primary"):
        rows = []
        bar = st.progress(0.0)
        for i, v in enumerate(values):
            p = {**params, pname: v}
            f, _ = walk_forward_cv(make_model(model_type, p), dev, features, sorted(val_seasons), start_year)
            rows.append({pname: v, "Log loss": f["Log loss"].mean(), "Std": f["Log loss"].std()})
            bar.progress((i + 1) / len(values))
        st.session_state["sweep"] = (pd.DataFrame(rows), pname, model_type)
    if "sweep" in st.session_state and st.session_state["sweep"][2] == model_type:
        sw, pn, _ = st.session_state["sweep"]
        best_v = sw.loc[sw["Log loss"].idxmin(), pn]
        xscale = alt.Scale(type="log") if pn in ("C", "learning_rate") else alt.Scale()
        line = alt.Chart(sw).mark_line(point=True).encode(
            x=alt.X(f"{pn}:Q", scale=xscale), y=alt.Y("Log loss:Q", scale=alt.Scale(zero=False)),
            tooltip=[pn, alt.Tooltip("Log loss", format=".4f")])
        rule = alt.Chart(pd.DataFrame({pn: [best_v]})).mark_rule(strokeDash=[4, 4], color="gray").encode(x=f"{pn}:Q")
        st.altair_chart(line + rule, width="stretch")
        st.success(f"Best {pn} = **{best_v}** (validation log loss {sw['Log loss'].min():.4f}). "
                   "Set this value in the sidebar, then confirm it on the Cross-validate tab.")
        st.dataframe(sw.round(4), hide_index=True)

# ---------------- Tab 3: test ----------------
with tab3:
    st.markdown(
        f"The **test seasons ({', '.join(map(str, TEST_SEASONS))})** were never used for tuning. "
        "Evaluate your final configuration here **only once you're done tuning**. If you keep adjusting settings until the "
        "test score looks good, the test set stops being an honest estimate of real-world performance."
    )
    if st.button("Evaluate on test seasons"):
        tr = dev[dev.season >= start_year]
        m = make_model(model_type, params)().fit(tr[features], tr["home_win"])
        t = test.dropna(subset=["market_prob"])
        p = m.predict_proba(t[features])[:, 1]
        res = pd.DataFrame([{"Model": f"Your {model_type.lower()}", **score(t.home_win.values, p)},
                            {"Model": "Betting market (closing)", **score(t.home_win.values, t.market_prob.values)}])
        st.dataframe(res.round(4), hide_index=True, width="stretch")
        gap = res.loc[0, "Log loss"] - res.loc[1, "Log loss"]
        st.markdown(
            f"On {len(t):,} unseen games your model scores **{res.loc[0, 'Accuracy']:.1%} accuracy** and "
            f"**{res.loc[0, 'Log loss']:.4f} log loss**. The market is "
            + (f"better by {gap:.4f} log loss. That's expected, because closing lines include injury and lineup news the model can't see."
               if gap > 0 else f"worse by {-gap:.4f} log loss. Impressive, but check it holds up across more seasons before trusting it.")
        )
sidebar_footer()
