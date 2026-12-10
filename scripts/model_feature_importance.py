"""Rebuild data/model_feature_importance.csv: permutation importance of every tuned model on the test seasons.

Run from the repo root:  python scripts/model_feature_importance.py
"""
import ast
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

bundle = joblib.load("models/fourth_down_model.joblib")
FEATURES, TEST, START = bundle["features"], bundle["test_seasons"], bundle["start_year"]
games = pd.read_csv("data/nfl_games_features.csv")
cv = pd.read_csv("data/cv_results.csv").set_index("model")


def params(model):
    return ast.literal_eval(re.sub(r"np\.float64\(([^)]+)\)", r"\1", cv.loc[model, "best_params"]))


models = {
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(
        C=params("Logistic regression")["logisticregression__C"], max_iter=3000)),
    "Random forest": RandomForestClassifier(n_estimators=400, random_state=42, n_jobs=-1, **params("Random forest")),
    "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1, verbosity=0, **params("XGBoost")),
}
train = games[(games.season >= START) & ~games.season.isin(TEST)]
test = games[games.season.isin(TEST)]
rows = []
for name, m in models.items():
    m.fit(train[FEATURES], train["home_win"])
    pi = permutation_importance(m, test[FEATURES], test["home_win"], scoring="neg_log_loss",
                                n_repeats=20, random_state=42, n_jobs=-1)
    for f, v in zip(FEATURES, pi.importances_mean):
        rows.append({"model": name, "feature": f, "importance": v})
out = pd.DataFrame(rows)
out["rank"] = out.groupby("model")["importance"].rank(ascending=False, method="first").astype(int)
out.to_csv("data/model_feature_importance.csv", index=False)
print(out.pivot(index="feature", columns="model", values="rank").sort_values("Logistic regression").to_string())
