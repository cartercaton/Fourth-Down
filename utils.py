"""Shared loaders and ML helpers for the Fourth Down app."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

ROOT = Path(__file__).parent
DATA = ROOT / "data"
MODELS = ROOT / "models"

FEATURE_GROUPS = {
    "Team strength": ["elo_diff", "diff_point_diff"],
    "Offense & defense efficiency": ["diff_off_epa", "diff_def_epa", "diff_off_pass_epa",
                                     "diff_off_rush_epa", "diff_off_success", "diff_def_success",
                                     "diff_to_margin"],
    "Quarterback": ["home_qb_change", "away_qb_change"],
    "Injuries": ["home_qb_out", "away_qb_out", "diff_off_starters_out", "diff_def_starters_out"],
    "Game context": ["rest_diff", "div_game", "dome", "temp", "wind", "neutral", "playoff"],
}

DATA_DICTIONARY = {
    "elo_diff": "Home Elo rating minus away Elo rating before the game (team strength).",
    "diff_point_diff": "Home minus away recent point differential (weighted toward recent games).",
    "diff_off_epa": "Home minus away offensive EPA per play: how many expected points each play adds.",
    "diff_def_epa": "Home minus away defensive EPA allowed per play (lower is better defense).",
    "diff_off_pass_epa": "Home minus away EPA per pass play.",
    "diff_off_rush_epa": "Home minus away EPA per rush play.",
    "diff_off_success": "Home minus away offensive success rate (share of plays with positive EPA).",
    "diff_def_success": "Home minus away success rate allowed on defense.",
    "diff_to_margin": "Home minus away recent turnover margin (takeaways minus giveaways).",
    "home_qb_change": "1 if the home team starts a different QB than in its previous game.",
    "away_qb_change": "1 if the away team starts a different QB than in its previous game.",
    "rest_diff": "Home days of rest minus away days of rest (capped at ±7).",
    "div_game": "1 if the teams are in the same division.",
    "dome": "1 if the game is played indoors (dome or closed roof).",
    "temp": "Game-time temperature (°F); domes set to 70.",
    "wind": "Wind speed (mph); domes set to 0.",
    "neutral": "1 if played at a neutral site (e.g., international games, Super Bowl).",
    "playoff": "1 for playoff games.",
    "home_qb_out": "1 if the home team's starting QB is listed Out or Doubtful on the final injury report.",
    "away_qb_out": "1 if the away team's starting QB is listed Out or Doubtful on the final injury report.",
    "diff_off_starters_out": "Home minus away number of other offensive starters listed Out or Doubtful.",
    "diff_def_starters_out": "Home minus away number of defensive starters listed Out or Doubtful.",
}


@st.cache_data
def load_games():
    df = pd.read_csv(DATA / "nfl_games_features.csv", parse_dates=["gameday"])
    return df


@st.cache_data
def load_csv(name, **kw):
    return pd.read_csv(DATA / name, **kw)


@st.cache_resource
def load_bundle():
    return joblib.load(MODELS / "fourth_down_model.joblib")


def score(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"Log loss": log_loss(y, p, labels=[0, 1]),
            "AUC": roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan,
            "Accuracy": accuracy_score(y, (p >= 0.5).astype(int))}


def walk_forward_cv(model_factory, data, features, val_seasons, start_year):
    """Train on all seasons before each validation season; return per-fold metrics and pooled predictions."""
    rows, preds = [], []
    for s in val_seasons:
        tr = data[(data.season >= start_year) & (data.season < s)]
        va = data[data.season == s]
        m = model_factory().fit(tr[features], tr["home_win"])
        p = m.predict_proba(va[features])[:, 1]
        rows.append({"Validation season": s, "Train games": len(tr), **score(va["home_win"].values, p)})
        preds.append(pd.DataFrame({"season": s, "y": va["home_win"].values, "p": p}))
    return pd.DataFrame(rows), pd.concat(preds)


def label_for(bundle, feature, value):
    binary = bundle.get("binary_labels", {})
    if feature in binary:
        return binary[feature][0 if value == 1 else 1]
    return bundle["labels"].get(feature, feature)


def contributions(bundle, row):
    """Exact per-feature log-odds contributions from the logistic regression explainer."""
    pipe = bundle["explainer"]
    scaler, lr = pipe.named_steps["standardscaler"], pipe.named_steps["logisticregression"]
    feats = bundle["features"]
    z = (row[feats].astype(float).values - scaler.mean_) / scaler.scale_
    out = pd.DataFrame({"feature": feats, "contribution": z * lr.coef_[0]})
    out["label"] = [label_for(bundle, f, row[f]) for f in feats]
    return out, float(lr.intercept_[0])


def american(ml):
    if pd.isna(ml):
        return "—"
    return f"+{int(ml)}" if ml > 0 else f"{int(ml)}"


def sidebar_footer():
    st.sidebar.markdown("---")
    st.sidebar.caption("Fourth Down · BSAN 750 · Data: nflverse. "
                       "For education and analysis, not betting advice.")
