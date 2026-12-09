import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.calibration import calibration_curve

from utils import load_bundle, load_csv, sidebar_footer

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
st.markdown("### 2 · Model selection (walk-forward cross-validation)")
st.dataframe(cv.rename(columns={"cv_log_loss": "CV log loss", "cv_std": "Std across folds", "best_params": "Tuned hyperparameters"})
             .round(4), hide_index=True, width="stretch")
st.markdown(
    f"**{BEST}** had the lowest validation log loss and was selected. All tuned models beat the Elo-only baseline, "
    "but differences among them are smaller than the fold-to-fold noise. Tuning pushed the tree models toward their "
    "*simplest* settings (shallow trees, slow learning). NFL outcomes are noisy, so simple models generalize best."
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
